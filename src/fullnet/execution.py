"""Foreground supervisor for a project tmux task; owns only its process group."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import threading
import tempfile
from contextlib import contextmanager
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .acceptance import (AcceptanceBlocked, freeze_contract, initialize,
                          record as acceptance_record, run_preflight,
                          summarize, verify_cleanup)
from .config import SUPPORTED_NPU_PLATFORMS, runtime
from .change_evidence import validate as validate_change_evidence
from .readiness import StartupLogGuard
from .evaluation import evaluate, headers, smoke_request, validate_samples
from .store import RunLock, append_json, experiment, inside, read_json, rows, state, utc, write_json


def profiler_deferred(c):
    """Whether this acceptance stage intentionally defers profiler setup."""
    contract = c.get("acceptance_contract", {})
    if contract.get("mode") == "quality-only":
        return True
    return "profile" in set(c.get("measurements", {}).get("deferred_stages", []))


@contextmanager
def graceful_termination():
    """Let the supervisor's finally block release its owned service on TERM."""
    installed = os.name == "posix" and threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM) if installed else None
    def terminate(signum, frame):
        raise InterruptedError("experiment supervisor received SIGTERM")
    if installed:
        signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        if installed:
            signal.signal(signal.SIGTERM, previous)


def plan(root, c, run_id, *, quality_only=None):
    root = Path(root).resolve()
    run = experiment(root, c["model"], run_id)
    c = runtime(c, root, run)
    source = Path(c["evaluation"]["dataset"]).resolve(strict=True)
    samples = rows(source)
    validate_samples(samples, c["evaluation"])
    contract = freeze_contract(c, len(samples), quality_only=quality_only)
    contract["run"] = str(run.resolve())
    # Frozen configs/datasets are owned by this experiment. Existing runs never overwritten.
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir()
    c["acceptance_contract"] = contract
    write_json(run / "config.json", c)
    write_json(run / "changes.json", c["resolved_changes"])
    with (run / "dataset.jsonl").open("x", encoding="utf-8") as output:
        for row in samples:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    state(run, "plan", "passed", model=c["model"], platform=c["platform"], samples=len(samples))
    initialize(run, contract)
    return run


def private_environment(run, c, root=None):
    env = os.environ.copy()
    env.update(c.get("env", {}))
    if env.get("ASCEND_CUSTOM_OPP_PATH") == "":
        env.pop("ASCEND_CUSTOM_OPP_PATH")
    if profiler_deferred(c):
        for key in (
            "VLLM_TORCH_PROFILER_DIR",
            "VLLM_TORCH_PROFILER_RECORD_SHAPES",
            "VLLM_TORCH_PROFILER_WITH_STACK",
            "VLLM_TORCH_PROFILER_WITH_FLOPS",
            "VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY",
        ):
            env.pop(key, None)
    paths = {"HOME": "home", "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
             "XDG_CONFIG_HOME": "home/config", "XDG_CACHE_HOME": "cache", "PIP_CACHE_DIR": "cache/pip",
             "TORCH_EXTENSIONS_DIR": "cache/torch-extensions", "TRITON_CACHE_DIR": "cache/triton",
             "CUDA_CACHE_PATH": "cache/cuda", "HF_HOME": "cache/huggingface", "HF_MODULES_CACHE": "cache/hf-modules",
             "HF_HUB_CACHE": "cache/huggingface/hub", "HF_XET_CACHE": "cache/huggingface/xet",
             "ASCEND_CACHE_PATH": "cache/ascend", "ASCEND_WORK_PATH": "tmp/ascend",
             "ASCEND_PROCESS_LOG_PATH": "logs/ascend", "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
             "VLLM_CACHE_ROOT": "cache/vllm", "PYTHONPYCACHEPREFIX": "cache/python"}
    if c["platform"] in SUPPORTED_NPU_PLATFORMS:
        paths["OMNI_DUMP_DIR"] = "logs/omni-dump"
    for key, relative in paths.items():
        path = inside(run, Path(run) / relative)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    # Unix IPC has a byte-length limit. Deep experiment directories and Chinese
    # project names can exceed it even when normal file operations succeed.
    project = Path(root) if root is not None else Path(run).parents[3]
    ipc_parent = inside(project, project / '.i')
    if c['platform'] != 'cpu-test' and len(str(ipc_parent).encode('utf-8')) + 9 + 37 > 107:
        raise ValueError('project root is too long for Unix IPC; use a shorter project directory')
    ipc_parent.mkdir(parents=True, exist_ok=True)
    ipc = tempfile.mkdtemp(prefix='', dir=ipc_parent)
    for key in ('TMPDIR', 'TMP', 'TEMP', 'VLLM_RPC_BASE_PATH'):
        env[key] = ipc
    if c["platform"] in SUPPORTED_NPU_PLATFORMS:
        visible_devices = ",".join(str(v) for v in c["devices"])
        env["ASCEND_RT_VISIBLE_DEVICES"] = visible_devices
        env["ASCEND_VISIBLE_DEVICES"] = visible_devices
    env["FULLNET_RUN"] = str(run)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def check_port(c):
    url = urllib.parse.urlparse(c["service"]["base_url"])
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost") or not url.port:
        raise ValueError("owned service base_url must use explicit loopback http port")
    with socket.socket() as probe:
        if probe.connect_ex((url.hostname, url.port)) == 0:
            raise ValueError("port already in use; refusing to connect to an unrelated service")


def stop_owned(process, timeout):
    if process is None:
        return
    if os.name == "posix":
        # Child workers can outlive a service root; signal our created group even if root exited.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.1)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    process.wait(timeout=timeout)


def service_identity(c):
    """Optional non-root uid for the service process only.

    The CANN profiler analysis stage (msprof) refuses to run when its euid
    differs from the CANN file owner (a root service on a non-root-owned CANN
    tree can make the export stage produce a CPU-only trace; the export stage still
    produced a CPU-only trace). The supervisor stays root for device guards and
    cleanup, while the service and its profiler children run as the owner.
    """
    spec = c["service"].get("uid")
    if not spec or os.name != "posix" or not hasattr(os, "getuid") or os.getuid() != 0:
        return None
    import pwd
    record = pwd.getpwuid(int(spec))

    def apply():
        os.setgroups([record.pw_gid])
        os.setgid(record.pw_gid)
        os.setuid(record.pw_uid)
    return apply


def _yield_service_paths(run, c, env):
    """Hand the service-writable trees to the service uid before launch."""
    spec = c["service"].get("uid")
    if not spec or os.name != "posix" or not hasattr(os, "getuid") or os.getuid() != 0:
        return
    import pwd
    record = pwd.getpwuid(int(spec))
    run_root = Path(run).resolve(strict=True)
    project = run_root.parents[3]
    ipc_root = (project / ".i").resolve(strict=True)
    ipc = Path(env.get("VLLM_RPC_BASE_PATH", ""))
    roots = [(run_root, run_root)]
    if ipc:
        try:
            ipc_real = ipc.resolve(strict=True)
            if ipc_real.is_relative_to(ipc_root) and ipc_real.parent == ipc_root:
                roots.append((ipc_real, ipc_root))
        except (OSError, RuntimeError):
            pass
    for base, boundary in roots:
        stack = [base]
        while stack:
            path = stack.pop()
            try:
                if path.is_symlink() or not path.resolve(strict=True).is_relative_to(boundary):
                    continue
                os.chown(path, record.pw_uid, record.pw_gid, follow_symlinks=False)
                if path.is_dir():
                    stack.extend(child for child in path.iterdir() if not child.is_symlink())
            except (OSError, RuntimeError):
                continue


def run_experiment(root, model, run_id, *, after_evaluation=None, keep_ready=False,
                   before_evaluation=None, pre_model_handoff=None):
    """Execute one frozen plan and return protocol plus acceptance outcomes.

    The callback arguments remain source-compatible.  For a new hardware plan
    the frozen contract supplies missing default measurement callbacks, so a
    caller cannot accidentally turn off required profile/performance stages by
    omitting CLI flags.
    """
    run = experiment(root, model, run_id)
    c = read_json(run / "config.json")
    if not isinstance(c.get("acceptance_contract"), dict):
        raise ValueError("this legacy experiment is read-only; create a new plan with an acceptance contract")
    current = read_json(run / "state.json")
    if pre_model_handoff is None:
        if current["phase"] != "plan":
            raise ValueError("this experiment has already started; inspect state and create a new run")
    else:
        allowed_handoff_phases = {"plan", "assets", "device_gate", "model_import"}
        phases = current.get("phases", {})
        if (current.get("phase") not in allowed_handoff_phases
                or not isinstance(phases, dict) or "execution" in phases):
            raise ValueError(
                "pre-model handoff is only allowed before execution starts"
            )
    process = None
    result = None
    env = None
    with graceful_termination(), RunLock(run):
        state(run, "execution", "running")
        try:
            check_port(c)
            env = private_environment(run, c, root)
            (run / "logs").mkdir(exist_ok=True)
            if pre_model_handoff is None:
                run_preflight(run, c, env, root)
            else:
                from .acceptance import reuse_pre_model_preflight
                reuse_pre_model_preflight(run, pre_model_handoff)
            for change in c["resolved_changes"]:
                argv = change["spec"]["verify_argv"]
                verification = change["spec"].get("verification")
                evidence_path = None
                if verification is not None:
                    evidence_path = Path(verification["evidence"])
                    if not evidence_path.resolve().is_relative_to(run.resolve()):
                        append_json(run / "change-evidence.jsonl", {
                            "change": change["name"], "status": "invalid_evidence",
                            "reason": "evidence_path_outside_run"})
                        raise RuntimeError("change verification evidence must be inside this run")
                    if evidence_path.exists() or evidence_path.is_symlink():
                        append_json(run / "change-evidence.jsonl", {
                            "change": change["name"], "status": "invalid_evidence",
                            "reason": "stale_evidence_before_command"})
                        raise RuntimeError("stale change verification evidence exists before command")
                append_json(run / "commands.jsonl", {"phase": "change_verify", "argv": argv, "at": utc()})
                try:
                    with (run / "logs" / (change["name"] + "-verify.log")).open("w", encoding="utf-8") as output:
                        verified = subprocess.run(argv, cwd=root, env=env, stdout=output,
                                                 stderr=subprocess.STDOUT, timeout=120)
                except subprocess.TimeoutExpired as exc:
                    if verification is not None:
                        append_json(run / "change-evidence.jsonl", {
                            "change": change["name"], "status": "command_timeout",
                            "reason": "verification_command_timeout"})
                        raise RuntimeError("change verification timed out: "+change["name"]) from exc
                    raise
                except OSError as exc:
                    if verification is not None:
                        append_json(run / "change-evidence.jsonl", {
                            "change": change["name"], "status": "command_failed",
                            "reason": type(exc).__name__})
                    raise
                if verified.returncode:
                    if verification is not None:
                        append_json(run / "change-evidence.jsonl", {
                            "change": change["name"], "status": "command_failed",
                            "reason": f"verification_exit_{verified.returncode}"})
                    raise RuntimeError("change verification failed: " + change["name"])
                if verification is not None:
                    verdict = validate_change_evidence(
                        evidence_path, change["name"], run=run.resolve(),
                        **{k: v for k, v in verification.items() if k != "evidence"},
                    )
                    append_json(run / "change-evidence.jsonl", verdict)
                    if verdict["status"] != "passed":
                        raise RuntimeError(
                            f"change verification evidence rejected: {change['name']} "
                            f"{verdict['status']} ({verdict.get('reason')})"
                        )
            argv = c["service"]["argv"]
            append_json(run / "commands.jsonl", {"phase": "service", "argv": argv, "at": utc()})
            preexec = service_identity(c)
            _yield_service_paths(run, c, env)
            if profiler_deferred(c):
                tools = {"env_updates": {}}
                write_json(run / "performance" / "profiler-tools.json", {
                    "acceptance": "deferred_by_user",
                    "prepared_before_launch": False,
                    "reason": "quality-only stage defers profile and performance",
                    "env_updates": {},
                })
                state(run, "profile", "deferred_by_user", reason="quality-only stage")
                state(run, "performance", "deferred_by_user", reason="quality-only stage")
            else:
                # Deferred import: measurements imports private_environment from here.
                from .measurements import prepare_profiler_tools, profile_requested
                # Profiler children are spawned by the running service, so the
                # msprof toolchain (shadow PATH + sqlite compat lib) must already
                # be part of the launch environment before the service starts.
                requested = profile_requested(c)
                tools = (prepare_profiler_tools(run, c, launch_env=env) if requested
                         else prepare_profiler_tools(run, c))
                if requested and not tools.get("parser_ready"):
                    raise RuntimeError("profiler parser is not ready before model launch")
            env.update(tools.get("env_updates") or {})
            with (run / "logs" / "service.log").open("w", encoding="utf-8") as output:
                popen_kwargs = {"cwd": root, "env": env, "stdout": output,
                                "stderr": subprocess.STDOUT,
                                "start_new_session": os.name == "posix"}
                if preexec is not None:
                    popen_kwargs["preexec_fn"] = preexec
                process = subprocess.Popen(argv, **popen_kwargs)
                write_json(run / "process.json", {"pid": process.pid, "argv": argv, "at": utc(), "cwd": str(root),
                           "ipc_directory": env['VLLM_RPC_BASE_PATH'], "keep_ready": keep_ready,
                           "service_uid": c["service"].get("uid")})
                deadline = time.monotonic() + c["service"].get("ready_timeout", 1800)
                startup_log = StartupLogGuard(run / "logs" / "service.log")
                while True:
                    startup_log.check()
                    if process.poll() is not None:
                        raise RuntimeError(f"service exited during load: {process.returncode}")
                    try:
                        req = urllib.request.Request(c["service"]["base_url"].rstrip("/") + "/models", headers=headers(c))
                        with urllib.request.urlopen(req, timeout=2) as reply:
                            models = json.loads(reply.read())["data"]
                        if c["service"]["served_model"] in {v["id"] for v in models}:
                            break
                    except (OSError, KeyError, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError("service readiness timed out")
                    time.sleep(.2)
                state(run, "startup", "passed", pid=process.pid)
                acceptance_record(run, "startup", "passed", pid=process.pid)
                if (c["service"].get("smoke") or {}).get("enabled", False):
                    state(run, "smoke", "running", max_tokens=c["service"]["smoke"].get("max_tokens", 8))
                    try:
                        smoke_request(run, c)
                    except BaseException as exc:
                        state(run, "smoke", "failed", error=type(exc).__name__, detail=str(exc))
                        raise
                    state(run, "smoke", "passed", record="smoke.json")
                    acceptance_record(run, "smoke", "passed", record="smoke.json")
                else:
                    state(run, "smoke", "not_run", reason="smoke is disabled in the frozen service config")
                    acceptance_record(run, "smoke", "not_run", reason="smoke is disabled in the frozen service config")

                contract = c["acceptance_contract"]
                if contract.get("hardware_validation") and not (c["service"].get("smoke") or {}).get("enabled", False):
                    raise AcceptanceBlocked("hardware plan requires a real generation smoke")

                # Direct Python callers get the same frozen defaults as the CLI.
                if contract.get("pd_kv_required") and before_evaluation is None:
                    from .measurements import pd_mixed_probe, pd_split_probe
                    if contract.get("pd_mode") == "split":
                        before_evaluation = pd_split_probe
                    elif contract.get("pd_mode") == "mixed":
                        before_evaluation = pd_mixed_probe
                    else:
                        raise AcceptanceBlocked("frozen P/D contract has no supported pd_mode")
                if after_evaluation is None and contract.get("mode") != "quality-only":
                    from .measurements import collect_performance, collect_profile
                    if contract.get("required_stages", {}).get("profile") or contract.get("required_stages", {}).get("performance"):
                        def default_after(path, config, evaluation_result):
                            if contract.get("required_stages", {}).get("profile"):
                                collect_profile(path, config)
                            if contract.get("required_stages", {}).get("performance"):
                                collect_performance(path, config)
                        after_evaluation = default_after

                if contract.get("pd_kv_required") and contract.get("pd_mode") == "split" and before_evaluation is None:
                    state(run, "pd_kv", "not_run", reason="frozen P/D KV gate was not invoked")
                    acceptance_record(run, "pd_kv", "not_run", reason="frozen P/D KV gate was not invoked")
                    raise AcceptanceBlocked("frozen P/D KV gate is required before evaluation")
                if before_evaluation is not None:
                    state(run, "before_evaluation", "running")
                    try:
                        before_evaluation(run, c)
                    except BaseException as exc:
                        state(run, "before_evaluation", "failed", error=type(exc).__name__, detail=str(exc))
                        state(run, "evaluation", "not_run", reason="before_evaluation gate failed")
                        raise
                    state(run, "before_evaluation", "passed")
                    if contract.get("pd_kv_required"):
                        filename = "pd-split-probe.json" if contract.get("pd_mode") == "split" else "pd-mixed-probe.json"
                        probe = read_json(run / "performance" / filename) if (run / "performance" / filename).is_file() else {}
                        if probe.get("acceptance") != "passed":
                            acceptance_record(run, "pd_kv", "failed", evidence="performance/" + filename)
                            raise AcceptanceBlocked("P/D KV gate has no accepted transfer evidence")
                        acceptance_record(run, "pd_kv", "passed", evidence="performance/" + filename)
                state(run, "evaluation", "running")
                result = evaluate(run, c)
                state(run, "evaluation", "passed" if result["protocol_pass"] else "failed",
                      quality_status=result["quality_status"], numerical_parity="not_run",
                      **{key: result[key] for key in ("attempted", "succeeded", "failed", "skipped", "timeout", "samples")})
                acceptance_record(run, "evaluation", "passed" if result["protocol_pass"] else "failed",
                                  protocol_pass=result["protocol_pass"], quality_status=result["quality_status"],
                                  samples=result["samples"], attempted=result["attempted"],
                                  truncated=sum(v.get("truncated", 0) for v in result.get("groups", [])))
                acceptance_record(run, "quality", "passed" if result["quality_status"] == "passed" else "not_specified" if result["quality_status"] == "not_specified" else "failed",
                                  score=result.get("score"), minimum_score=result.get("minimum_score"))
                protocol_complete = result["protocol_pass"]
                quality_passed = result["quality_status"] == "passed"
                state(run, "execution", "completed" if protocol_complete else "failed",
                      protocol_pass=protocol_complete, quality_status=result["quality_status"])
                if protocol_complete and quality_passed and after_evaluation is not None:
                    after_evaluation(run, c, result)
                elif protocol_complete and not quality_passed:
                    for stage in ("profile", "performance"):
                        if contract.get("required_stages", {}).get(stage):
                            acceptance_record(run, stage, "blocked", reason="quality gate is not passed")
                            state(run, stage, "blocked", reason="quality gate is not passed")
                if protocol_complete and keep_ready:
                    state(run, 'serving', 'ready', pid=process.pid, base_url=c['service']['base_url'])
                    print(json.dumps({'serving': 'ready', 'run': str(run), 'pid': process.pid,
                                      'base_url': c['service']['base_url']}), flush=True)
                    code = process.wait()
                    state(run, 'serving', 'stopped', service_exit=code)
                    if code:
                        raise RuntimeError(f'retained service exited: {code}')
                return result
        except BaseException as exc:
            state(run, "execution", "failed", error=type(exc).__name__, detail=str(exc))
            raise
        finally:
            cleanup_started_at = utc()
            state(run, "cleanup", "running", cleanup_started_at=cleanup_started_at)
            try:
                stop_owned(process, c["service"].get("shutdown_timeout", 10))
                signalled = True
            except BaseException as exc:
                signalled = False
                state(run, "cleanup", "failed", signal_error=type(exc).__name__, detail=str(exc))
            cleanup_stopped_at = utc()
            state(run, "cleanup", "process_group_signalled" if signalled else "failed",
                  service_exit=None if process is None else process.poll(),
                  cleanup_started_at=cleanup_started_at, cleanup_stopped_at=cleanup_stopped_at)
            verification = verify_cleanup(run, c, env or os.environ.copy(), root, keep_ready=keep_ready)
            state(run, "cleanup", "process_group_signalled" if signalled else "failed",
                  service_exit=None if process is None else process.poll(),
                  cleanup_started_at=cleanup_started_at, cleanup_stopped_at=cleanup_stopped_at,
                  device_release=verification, resource_verification=verification)
            summary = summarize(run, c, result)
            if result is not None:
                result.update(summary)
