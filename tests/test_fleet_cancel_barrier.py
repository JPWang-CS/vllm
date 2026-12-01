"""CPU tests for pending fleet cancellation and runner port preflight."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/ops/registered_fleet_bridge.py"


def test_group_scan_ignores_process_disappearing_during_inspection(tmp_path):
    bridge = _bridge(); proc = tmp_path / 'proc'; proc.mkdir()
    (proc / '123').mkdir()  # Process disappeared before its stat was read.
    job = tmp_path / 'job'; job.mkdir()
    record = job / 'process.json'
    record.write_text(json.dumps({'pid': 777, 'pgid': 777, 'argv': ['python', str(job/'run.py')]}))
    tree = ast.parse(bridge.STATUS_READER)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'owned_group_resource')
    namespace = {'pathlib': SimpleNamespace(Path=lambda _: proc), 'json': json,
                 'safe_file': lambda name: record if name == 'process.json' else None, 'j': job}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'group-scan', 'exec'), namespace)
    assert namespace['owned_group_resource']() == (False, [], False, [])


def _bridge():
    spec = importlib.util.spec_from_file_location("fleet_cancel_barrier_bridge", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _MemoryStream(io.BytesIO):
    def __init__(self, owner, path, initial=b"", writable=False):
        super().__init__(initial)
        self.owner, self.path, self.writable = owner, path, writable
        if writable:
            self.seek(0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.writable:
            self.owner.files[self.path] = self.getvalue()


class _MemorySFTP:
    def __init__(self):
        self.files = {}

    def open(self, path, mode):
        path = str(path)
        if "r" in mode:
            if path not in self.files:
                raise FileNotFoundError(path)
            return _MemoryStream(self, path, self.files[path])
        return _MemoryStream(self, path, writable=True)

    def posix_rename(self, source, destination):
        self.files[destination] = self.files.pop(source)

    def stat(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return object()

    def listdir(self, path):
        prefix = str(path).rstrip("/") + "/"
        names = []
        for value in self.files:
            if value.startswith(prefix) and "/" not in value[len(prefix):]:
                names.append(value[len(prefix):])
        return sorted(set(names))

    def close(self):
        return None


class _Helper:
    def __init__(self, *, existence=1, status_payload=None):
        self.existence = existence
        self.status_payload = status_payload or {}
        self.calls = []

    def mkdirs(self, _sftp, _path, _mode):
        return None

    def call(self, _client, command, body=None, timeout=45):
        self.calls.append((command, body, timeout))
        if command.startswith("test -d "):
            return self.existence, "", ""
        return 0, json.dumps(self.status_payload), ""


def _broker(bridge, helper, sftp, tmp_path):
    return bridge.Broker(
        helper=helper,
        control=object(),
        project="/control/project",
        task="task",
        targets={"host-a": {
            "project": "/target/project",
            "management": "/management",
            "container": "container-a",
        }},
        local=tmp_path / "local",
    )


def _run_request(request_id="run-01", *, host="host-a", job="job-01"):
    return {
        "request_id": request_id,
        "action": "run",
        "host": host,
        "job": job,
        "script": "repair/probe.py",
        "devices": [],
        "args": [],
        "framework_source": {
            "schema": 1,
            "branch": "main",
            "receipt_path": ".runtime/framework-source.json",
        },
    }


def _cancel_request(original="run-01", *, host="host-a", job="job-01", request_id=None):
    return {
        "request_id": request_id or "cancel-" + original,
        "action": "cancel",
        "host": host,
        "job": job,
        "devices": [],
        "args": [],
    }


def _stage_request(sftp, request):
    path = "/control/project/runs/task/fleet/requests/" + request["request_id"] + ".json"
    sftp.files[path] = json.dumps(request).encode()


def test_cleanup_batch_reads_run_history_once(tmp_path):
    bridge = _bridge(); sftp = _MemorySFTP()
    broker = _broker(bridge, _Helper(), sftp, tmp_path)
    for n in range(3):
        _stage_request(sftp, _run_request(f'run-{n}', job=f'job-{n}'))
    reads = []
    original = broker._read_sftp_json
    def observed(source, path):
        if '/requests/' in str(path): reads.append(str(path))
        return original(source, path)
    broker._read_sftp_json = observed
    broker._persist_cancel_tombstone(sftp, _cancel_request(job='job-0', request_id='cleanup-0'))
    assert len(reads) == 3
    broker._persist_cancel_tombstone(sftp, _cancel_request(job='job-1', request_id='cleanup-1'))
    assert len(reads) == 3
    broker._cancel_run_snapshot = None
    _stage_request(sftp, _run_request('run-new', job='job-new'))
    broker._persist_cancel_tombstone(sftp, _cancel_request(job='job-new', request_id='cleanup-new'))
    assert len(reads) == 7


def test_cancel_before_run_persists_tombstone_and_blocks_late_run(tmp_path):
    bridge = _bridge()
    sftp = _MemorySFTP()
    helper = _Helper()
    broker = _broker(bridge, helper, sftp, tmp_path)
    run = _run_request()
    cancel = _cancel_request()
    _stage_request(sftp, run)

    first = broker._persist_cancel_tombstone(sftp, cancel)
    second = broker._persist_cancel_tombstone(sftp, cancel)
    assert first == second
    tombstone_path = "/control/project/runs/task/fleet/cancelled-run-01.json"
    assert tombstone_path in sftp.files
    tombstone = json.loads(sftp.files[tombstone_path])
    assert tombstone["original_request_id"] == "run-01"
    assert tombstone["host"] == "host-a"
    assert tombstone["job"] == "job-01"

    result = broker.execute(run, sftp)
    assert result == {
        "cancelled": True,
        "pending_cancelled": True,
        "cancelled_pending": True,
        "job_exists": False,
        "launch_prevented": True,
        "workload_started": False,
        "original_request_id": "run-01",
        "host": "host-a",
        "job": "job-01",
    }
    assert helper.calls == []


def test_repeated_pending_cancel_returns_distinct_pending_contract(tmp_path):
    bridge = _bridge()
    sftp = _MemorySFTP()
    helper = _Helper(existence=1)
    broker = _broker(bridge, helper, sftp, tmp_path)
    run = _run_request()
    cancel = _cancel_request()
    _stage_request(sftp, run)

    first = broker._cancel_request(cancel, sftp, object(), "/target/project", "container-a")
    second = broker._cancel_request(cancel, sftp, object(), "/target/project", "container-a")
    assert first["cancelled"] is True
    assert first["pending_cancelled"] is True
    assert first["job_exists"] is False
    assert second["pending_cancelled"] is True
    assert second["job_exists"] is False


def test_partial_staging_cancel_returns_safe_cancelled_before_launch_terminal(tmp_path):
    bridge = _bridge()
    sftp = _MemorySFTP()
    helper = _Helper(existence=0, status_payload={
        "launch-state.json": json.dumps({"status": "staged"}),
        "resources": {
            "wrapper_alive": False, "service_alive": False,
            "owned_group_alive": False, "identity_mismatch": False,
        },
    })
    broker = _broker(bridge, helper, sftp, tmp_path)
    _stage_request(sftp, _run_request())

    result = broker._cancel_request(_cancel_request(), sftp, object(), "/target/project", "container-a")
    assert result["cancelled"] is True
    assert result["pending_cancelled"] is True
    assert result["job_exists"] is True
    assert result["launch_prevented"] is True
    assert result["workload_started"] is False
    assert result["state.json"] == {
        "status": "exited", "exit": 0,
        "cancelled_before_launch": True, "workload_started": False,
    }


def test_cleanup_cancel_id_binds_by_unique_original_host_and_job(tmp_path):
    bridge = _bridge()
    sftp = _MemorySFTP()
    broker = _broker(bridge, _Helper(), sftp, tmp_path)
    _stage_request(sftp, _run_request())

    tombstone = broker._persist_cancel_tombstone(
        sftp, _cancel_request(request_id="cleanup-cancel-run-01"))
    assert tombstone["original_request_id"] == "run-01"
    assert tombstone["cancel_request_id"] == "cleanup-cancel-run-01"


def test_cancel_identity_mismatch_cannot_cancel_original_request(tmp_path):
    bridge = _bridge()
    sftp = _MemorySFTP()
    broker = _broker(bridge, _Helper(), sftp, tmp_path)
    _stage_request(sftp, _run_request(host="host-a", job="job-01"))

    with pytest.raises(ValueError, match="host/job identity mismatch"):
        broker._persist_cancel_tombstone(sftp, _cancel_request(host="host-a", job="job-other"))
    assert not any("cancelled-run-01.json" in path for path in sftp.files)


def test_poll_prioritizes_cancel_requests_before_run_requests(tmp_path):
    bridge = _bridge()
    sftp = _MemorySFTP()
    run = _run_request()
    cancel = _cancel_request()
    _stage_request(sftp, run)
    _stage_request(sftp, cancel)
    helper = _Helper()
    broker = _broker(bridge, helper, sftp, tmp_path)
    broker.heartbeat = lambda *_args, **_kwargs: None
    actions = []

    def execute(request, _source):
        actions.append(request["action"])
        return {"action": request["action"]}

    broker.execute = execute

    class Control:
        def open_sftp(self):
            return sftp

    broker.control = Control()
    broker.poll()
    assert actions == ["cancel", "run"]


def test_run_has_second_tombstone_barrier_after_staging_before_tmux():
    bridge = _bridge()
    source = __import__("inspect").getsource(bridge.Broker.execute)
    assert source.count("_read_cancel_tombstone(source, value)") >= 2
    assert source.rfind("_read_cancel_tombstone(source, value)") < source.index("sock =")
    assert source.index("sock =") < source.index("new-session")


def _runner_namespace(bridge, job):
    tree = ast.parse(bridge.RUNNER, filename="fleet_runner")
    wanted = {"write", "port_preflight"}
    nodes = [node for node in tree.body
             if isinstance(node, (ast.Import, ast.ImportFrom))
             or isinstance(node, ast.FunctionDef) and node.name in wanted]
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"j": job}
    exec(compile(module, "fleet_runner_port_helpers", "exec"), namespace)

    def write(name, value):
        path = job / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value), encoding="utf-8")
        temporary.replace(path)

    namespace["write"] = write
    return namespace


def test_port_preflight_busy_port_fails_without_starting_child(tmp_path):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    namespace = _runner_namespace(bridge, job)
    occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    occupied.bind(("127.0.0.1", 0))
    port = occupied.getsockname()[1]
    occupied.listen(1)
    config = {"args": [json.dumps({"_fullnet_ports": {"api": port}})]}

    child_started = []
    with pytest.raises(RuntimeError, match="port preflight failed"):
        namespace["port_preflight"](job, config)
        child_started.append(subprocess.Popen([sys.executable, "-c", "pass"]))
    occupied.close()
    assert child_started == []
    receipt = json.loads((job / "port-preflight.json").read_text(encoding="utf-8"))
    assert receipt["phase"] == "port_preflight"
    assert receipt["status"] == "failed"


def test_port_preflight_free_port_and_default_no_port_behavior(tmp_path):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    namespace = _runner_namespace(bridge, job)
    free = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    namespace["port_preflight"](job, {"args": [json.dumps({"_fullnet_ports": {"api": port}})]})
    receipt = json.loads((job / "port-preflight.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "passed"
    assert receipt["ports"] == [{"name": "api", "port": port, "bindable": True}]

    other = tmp_path / "other"
    other.mkdir()
    namespace = _runner_namespace(bridge, other)
    namespace["port_preflight"](other, {"args": []})
    assert not (other / "port-preflight.json").exists()


def test_status_reader_returns_service_resources_and_port_receipt(tmp_path):
    bridge = _bridge()
    root = tmp_path / "project"
    job = root / "runs" / "task" / "fleet-jobs" / "job"
    job.mkdir(parents=True)
    (job / "process.json").write_text(json.dumps({
        "pid": 999999, "pgid": 999999, "argv": ["python3", str(job / "repair.py")],
    }), encoding="utf-8")
    (job / "service-process.json").write_text(json.dumps({
        "pid": 0, "argv": ["python3", "service.py"],
    }), encoding="utf-8")
    (job / "port-preflight.json").write_text(json.dumps({
        "phase": "port_preflight", "status": "passed", "ports": [],
    }), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", "-c", bridge.STATUS_READER,
         str(job), str(root), "task", "status"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "service-process.json" in payload
    assert "port-preflight.json" in payload
    assert payload["resources"] == {
        "wrapper_alive": False,
        "service_alive": False,
        "owned_group_alive": False,
        "group_pids": [],
        "zombie_pids": [],
        "identity_mismatch": True,
    }


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires Linux procfs")
def test_status_reader_ignores_zombie_leader_and_records_zombie_pid(tmp_path):
    bridge = _bridge()
    root = tmp_path / "project"
    job = root / "runs" / "task" / "fleet-jobs" / "job"
    job.mkdir(parents=True)
    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    zombie = Path("/proc") / str(child.pid) / "stat"
    for _ in range(50):
        if zombie.is_file() and zombie.read_text(encoding="utf-8").rsplit(") ", 1)[1].split()[0] in {"Z", "X"}:
            break
        time.sleep(0.02)
    else:
        child.kill()
        child.wait()
        pytest.fail("child did not become a zombie for the procfs fixture")
    pgid = os.getpgid(child.pid)
    (job / "process.json").write_text(json.dumps({
        "pid": child.pid, "pgid": pgid, "argv": [sys.executable, "-c", "pass"],
    }), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", "-c", bridge.STATUS_READER,
         str(job), str(root), "task", "status"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    resources = json.loads(result.stdout)["resources"]
    assert resources["wrapper_alive"] is False
    assert resources["owned_group_alive"] is False
    assert resources["identity_mismatch"] is False
    assert child.pid in resources["zombie_pids"]
    child.wait()
