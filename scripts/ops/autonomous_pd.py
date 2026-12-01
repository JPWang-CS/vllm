"""Continuous P/D queue: wait, confirm, submit and observe without an AI.

A task-owned driver binds the existing fleet/case API to model-specific argv.
The driver is Python code in the authorized task, not a shell command template.
"""
import argparse
import errno
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time


class ResourceWindowChanged(RuntimeError):
    """Only a proved, cleaned, never-started role may return to the queue."""
    def __init__(self, evidence):
        super().__init__('device window changed')
        self.evidence = evidence


def save(path, value):
    tmp = path.with_suffix('.stage')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def _lock_busy(exc):
    return isinstance(exc, BlockingIOError) or (
        isinstance(exc, OSError) and exc.errno in {errno.EAGAIN, errno.EACCES})


def acquire_task_lock(task, recover_failed, acquire_once, *, clock=time.time,
                      sleep=time.sleep, timeout=900, interval=5):
    """Acquire the task lock, waiting only for an explicitly requested recovery."""
    if not recover_failed:
        return acquire_once()
    started=clock();deadline=started+timeout;attempts=0
    wait_path=Path(task)/'AUTONOMOUS_PD_LOCK_WAIT.json'
    while True:
        try:
            result=acquire_once()
            save(wait_path,{'status':'acquired','checked_at':clock(),'attempts':attempts,
                            'deadline':deadline})
            return result
        except BaseException as exc:
            if not _lock_busy(exc):raise
            attempts+=1;now=clock()
            save(wait_path,{'status':'waiting' if now<deadline else 'timed_out',
                            'checked_at':now,'attempts':attempts,'deadline':deadline})
            if now>=deadline:raise TimeoutError('task lock wait exceeded recovery timeout') from exc
            sleep(min(interval,max(0,deadline-now)))


class Queue:
    def __init__(self, task, identity, roles, driver, *, poll=30, deadline=28800, clock=time.time, sleep=time.sleep):
        self.task = Path(task).resolve(strict=True)
        self.path = self.task / 'AUTONOMOUS_PD_STATE.json'
        self.clock, self.sleep = clock, sleep
        self.driver, self.roles, self.poll = driver, tuple(roles), poll
        self.end = clock() + deadline
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            'identity': identity, 'status': 'WAITING', 'entries': {}, 'intents': {}, 'attempts': 0}
        if self.state.get('identity') != identity:
            raise ValueError('queue identity differs; preserve old state')

    def update(self, status, **values):
        self.state.update(status=status, at=self.clock(), **values)
        save(self.path, self.state)

    def run(self):
        """Success requires all role processes and model logs, not an idle window."""
        try:
            prepare=getattr(self.driver,'prepare_attempt',None)
            if callable(prepare):
                self.update('RECOVERING_RESOURCES')
                proof=prepare(self.state['entries'],self.state['intents'])
                self.update('WAITING',resource_preparation=proof)
            while self.clock() < self.end:
                missing = [r for r in self.roles if r not in self.state['entries']]
                # Recover the exact previous intent before looking for another card.
                for role in list(missing):
                    intent = self.state['intents'].get(role)
                    if intent:
                        recovered = self.driver.adopt(role, intent)
                        if recovered:
                            self.state['entries'][role] = recovered
                            missing.remove(role)
                if missing:
                    self.update('WAITING', attempts=self.state['attempts'] + 1)
                    first = self.driver.scan(missing)
                    if not first or any(r not in first for r in missing):
                        self.sleep(self.poll); continue
                    # The second query happens in this same process, not in an AI turn.
                    second = self.driver.confirm(first, missing)
                    if not second:
                        self.update('WAITING', reason='device window changed before submission')
                        self.sleep(self.poll); continue
                    for role in missing:
                        choice = second[role]
                        intent = self.state['intents'].get(role)
                        if intent is None:
                            intent = self.driver.intent(role, choice)
                            self.state['intents'][role] = intent
                        self.update('SUBMITTING', current_role=role)
                        # submit must adopt the exact request/job if it already exists.
                        try:
                            receipt = self.driver.submit(role, choice, intent)
                        except ResourceWindowChanged as exc:
                            proof = exc.evidence
                            if (not isinstance(proof, dict) or proof.get('model_started') is not False
                                    or proof.get('cleanup_verified') is not True
                                    or proof.get('pending_request') is not False
                                    or not intent.get('request_id')
                                    or proof.get('request_id') != intent.get('request_id')):
                                raise RuntimeError('resource requeue lacks bound no-workload/cleanup evidence') from exc
                            self.state.setdefault('resource_requeues', []).append({'role': role, 'intent': intent, 'proof': proof})
                            del self.state['intents'][role]
                            self.update('WAITING', reason='proved resource rejection before workload')
                            break
                        if not receipt:
                            raise RuntimeError('submit returned no bound request/job receipt')
                        self.state['entries'][role] = receipt
                        self.update('OBSERVING')
                evidence = {}
                for role, entry in self.state['entries'].items():
                    value = self.driver.observe(role, entry)
                    if value.get('failed'):
                        raise RuntimeError(f'{role} failed: {value.get("error", "see original job log")}')
                    evidence[role] = value
                self.update('OBSERVING', evidence=evidence)
                started = len(evidence) == len(self.roles) and all(
                    type(e.get('pid')) is int and e['pid'] > 0
                    and e.get('job_identity_matches') is True and bool(e.get('model_log'))
                    and e.get('model_started') is True for e in evidence.values())
                if started:
                    self.update('MODELS_STARTED', evidence=evidence)
                    # Model/evaluation-specific continuation is also a normal process.
                    continuation = self.driver.continue_after_start(self.state['entries'], evidence)
                    if not isinstance(continuation, dict) or not (
                        continuation.get('status') == 'completed' and continuation.get('exit') == 0
                        and continuation.get('evidence') or
                        continuation.get('status') == 'running' and type(continuation.get('pid')) is int
                        and continuation['pid'] > 0 and continuation.get('identity')):
                        raise RuntimeError('post-start continuation has no durable execution evidence')
                    self.update('COMPLETED' if continuation['status'] == 'completed' else 'CONTINUATION_SUBMITTED',
                                evidence=evidence, continuation=continuation)
                    return 0
                self.sleep(self.poll)
            raise TimeoutError('queue deadline reached before all models started')
        except BaseException as exc:
            self.update('FAILED', error_type=type(exc).__name__, error=str(exc)[:1500])
            cleanup = getattr(self.driver, 'on_failure', None)
            if callable(cleanup):
                try:
                    self.update('FAILED', cleanup=cleanup(self.state['entries'], exc))
                except Exception as cleanup_exc:
                    self.update('FAILED', cleanup_error=str(cleanup_exc)[:1500])
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--driver', type=Path)
    p.add_argument('--identity')
    p.add_argument('--status', action='store_true')
    p.add_argument('--roles', nargs='+', default=['producer', 'consumer'])
    p.add_argument('--poll-seconds', type=float, default=30)
    p.add_argument('--deadline-seconds', type=float, default=28800)
    p.add_argument('--recover-failed', action='store_true')
    a = p.parse_args()
    project,task=a.project.resolve(strict=True),a.task.resolve(strict=True)
    if not task.is_relative_to(project/'runs'):raise ValueError('task must be in this project')
    if a.status:
        value=json.loads((task/'AUTONOMOUS_PD_STATE.json').read_text(encoding='utf-8'))
        print(json.dumps({k:value.get(k) for k in ('identity','status','at','attempts','error','error_type')},ensure_ascii=False))
        return 0
    if a.driver is None or not a.identity:raise ValueError('--driver and --identity are required for execution')
    driver=a.driver.resolve(strict=True)
    if not task.is_relative_to(project / 'runs') or not driver.is_relative_to(task):
        raise ValueError('driver and task must be in this project task')
    if len(set(a.roles)) != len(a.roles) or a.poll_seconds < 1 or a.deadline_seconds <= 0:
        raise ValueError('invalid roles/poll/deadline')
    # Advisory OS lock, automatically released on crash; no stale PID guessing.
    with (task / 'AUTONOMOUS_PD.lock').open('a+b') as lock:
        def acquire_once():
            if os.name == 'nt':
                import msvcrt
                if os.fstat(lock.fileno()).st_size == 0:lock.write(b'0');lock.flush()
                lock.seek(0);msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        acquire_task_lock(task,a.recover_failed,acquire_once)
        spec = importlib.util.spec_from_file_location('task_pd_driver', driver)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        def terminate(signum, frame):
            raise InterruptedError('queue received termination signal')
        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            driver_instance=module.Driver(project,task)
            queue=Queue(task,a.identity,a.roles,driver_instance,poll=a.poll_seconds,deadline=a.deadline_seconds)
            if queue.state.get('status')=='FAILED':
                if not a.recover_failed:raise RuntimeError('failed queue requires explicit --recover-failed')
                driver_instance.prepare_attempt({}, {})
                save(task/('AUTONOMOUS_PD_STATE.before-recovery-'+str(time.time_ns())+'.json'),queue.state)
                driver_instance.reset_failed_attempt()
                queue.state={'identity':a.identity,'status':'WAITING','entries':{},'intents':{},'attempts':0}
                queue.update('WAITING',recovery_cleanup_verified=True)
            return queue.run()
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    # Drivers import the public exception by its package name. The CLI must
    # expose this same module, otherwise two distinct exception classes exist.
    sys.modules['scripts.ops.autonomous_pd'] = sys.modules[__name__]
    raise SystemExit(main())
