"""CPU-only tests for the registered fleet runner's device wait gate."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess as real_subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/ops/registered_fleet_bridge.py"


def _bridge():
    spec = importlib.util.spec_from_file_location("registered_fleet_bridge_device_wait", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runner_namespace(bridge, job=None):
    job = Path(job or Path.cwd()).resolve()
    namespace = {}
    tree = ast.parse(bridge.RUNNER, filename="fleet_runner")
    wanted = {"health_status_ok", "process_table_empty", "write",
              "device_wait_budget", "wait_device_gate"}
    nodes = [node for node in tree.body
             if isinstance(node, (ast.Import, ast.ImportFrom))
             or isinstance(node, ast.FunctionDef) and node.name in wanted]
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "fleet_runner_device_wait_helpers", "exec"), namespace)
    namespace["j"] = job

    def write(name, value):
        path = job / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    namespace["write"] = write
    return namespace


class _FakeSubprocess:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def run(self, argv, **kwargs):
        self.calls.append(list(argv))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return SimpleNamespace(
            returncode=response.get("returncode", 0),
            stdout=response.get("stdout", ""),
            stderr=response.get("stderr", ""),
        )


class _FakeClock:
    def __init__(self, now=100.0):
        self.now = now
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _healthy_idle():
    return {"stdout": "Health: OK"}, {"stdout": "No process in device"}


def _healthy_busy():
    return {"stdout": "Health: OK"}, {"stdout": "Process id 123 python3"}


def _responses(*rounds):
    values = []
    for health, proc in rounds:
        values.extend((health, proc))
    return values


def _install_clock_and_writer(namespace, job, clock):
    namespace["time"] = SimpleNamespace(time=clock.time, sleep=clock.sleep)

    # The implementation may call its existing runner writer positionally or
    # use the same five fields directly.  This writer gives the exposed gate a
    # task-local, atomic-enough fixture sink without touching the real runner.
    def write(name, value):
        path = job / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    namespace["write"] = write


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], 0),
        (["not-json"], 0),
        ([json.dumps({"mode": "probe"})], 0),
        ([json.dumps({"_fullnet_device_wait_seconds": 0})], 0),
        ([json.dumps({"_fullnet_device_wait_seconds": 15})], 15),
    ],
)
def test_device_wait_budget_defaults_to_zero_and_reads_one_json_object(args, expected):
    bridge = _bridge()
    namespace = _runner_namespace(bridge)
    assert namespace["device_wait_budget"]({"args": args}) == expected


@pytest.mark.parametrize("value", [-1, 43201, True, 1.5, "5", None])
def test_device_wait_budget_rejects_invalid_explicit_values(value):
    bridge = _bridge()
    namespace = _runner_namespace(bridge)
    with pytest.raises((TypeError, ValueError), match="fullnet_device_wait_seconds"):
        namespace["device_wait_budget"]({"args": [json.dumps({"_fullnet_device_wait_seconds": value})]})


def test_busy_then_idle_gate_writes_attempts_and_allows_real_child(tmp_path):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    namespace = _runner_namespace(bridge, job)
    clock = _FakeClock()
    _install_clock_and_writer(namespace, job, clock)
    fake = _FakeSubprocess(_responses(_healthy_busy(), _healthy_idle()))
    namespace["subprocess"] = fake
    config = {"job": "job-03", "devices": [3],
              "args": [json.dumps({"_fullnet_device_wait_seconds": 20})]}

    namespace["wait_device_gate"](job, config, "npu-smi", {})

    child = real_subprocess.Popen(
        [sys.executable, "-c", "print('workload-child-ran')"],
        stdout=real_subprocess.PIPE,
        stderr=real_subprocess.PIPE,
        text=True,
    )
    stdout, stderr = child.communicate(timeout=10)
    assert child.returncode == 0, stderr
    assert "workload-child-ran" in stdout
    assert len(fake.calls) == 4
    assert clock.sleeps == [5]
    wait = json.loads((job / "device-wait.json").read_text(encoding="utf-8"))
    assert wait["status"] == "ready"
    assert wait["attempts"] == 2
    assert wait["devices"] == [3]
    assert wait["busy_devices"] == []
    assert wait["deadline"] == 120.0


def test_busy_gate_stops_at_deadline_without_starting_child(tmp_path):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    namespace = _runner_namespace(bridge, job)
    clock = _FakeClock()
    _install_clock_and_writer(namespace, job, clock)
    fake = _FakeSubprocess(_responses(_healthy_busy(), _healthy_busy(), _healthy_busy()))
    namespace["subprocess"] = fake
    config = {"job": "job-04", "devices": [4],
              "args": [json.dumps({"_fullnet_device_wait_seconds": 6})]}

    with pytest.raises(TimeoutError, match="deadline"):
        namespace["wait_device_gate"](job, config, "npu-smi", {})

    assert len(fake.calls) == 6
    assert clock.sleeps == [5, 1]
    wait = json.loads((job / "device-wait.json").read_text(encoding="utf-8"))
    assert wait["status"] == "waiting"
    assert wait["attempts"] == 3
    assert wait["deadline"] == 106.0
    assert not (job / "process.json").exists()


@pytest.mark.parametrize(
    "responses,match",
    [
        (_responses(({"stdout": "Health: Fault"}, {"stdout": "No process in device"})), "health/query failed"),
        (_responses(({"returncode": 1, "stderr": "npu-smi failed"}, {"stdout": "No process in device"})), "query"),
    ],
)
def test_health_or_query_failure_fails_immediately_without_sleep(tmp_path, responses, match):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    namespace = _runner_namespace(bridge, job)
    clock = _FakeClock()
    _install_clock_and_writer(namespace, job, clock)
    fake = _FakeSubprocess(responses)
    namespace["subprocess"] = fake
    config = {"job": "job-05", "devices": [5],
              "args": [json.dumps({"_fullnet_device_wait_seconds": 60})]}

    with pytest.raises(RuntimeError, match=match):
        namespace["wait_device_gate"](job, config, "npu-smi", {})

    assert clock.sleeps == []


def test_cancel_file_stops_before_any_device_query_or_child(tmp_path):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    (job / "CANCEL").write_text("", encoding="utf-8")
    namespace = _runner_namespace(bridge, job)
    clock = _FakeClock()
    _install_clock_and_writer(namespace, job, clock)
    fake = _FakeSubprocess([])
    namespace["subprocess"] = fake
    config = {"job": "job-06", "devices": [6],
              "args": [json.dumps({"_fullnet_device_wait_seconds": 60})]}

    with pytest.raises(InterruptedError, match="device wait cancelled before workload"):
        namespace["wait_device_gate"](job, config, "npu-smi", {})

    assert fake.calls == []
    assert clock.sleeps == []
    assert not (job / "device-wait.json").exists()
    assert not (job / "process.json").exists()


def test_default_zero_busy_behavior_raises_without_waiting_or_wait_receipt(tmp_path):
    bridge = _bridge()
    job = tmp_path / "job"
    job.mkdir()
    namespace = _runner_namespace(bridge, job)
    clock = _FakeClock()
    _install_clock_and_writer(namespace, job, clock)
    fake = _FakeSubprocess(_responses(_healthy_busy()))
    namespace["subprocess"] = fake
    config = {"job": "job-07", "devices": [7], "args": []}

    with pytest.raises(RuntimeError, match="not confirmed healthy and empty"):
        namespace["wait_device_gate"](job, config, "npu-smi", {})

    assert len(fake.calls) == 2
    assert clock.sleeps == []
    assert not (job / "device-wait.json").exists()


def test_status_reader_exposes_device_wait_json(tmp_path):
    bridge = _bridge()
    root = tmp_path / "project"
    job = root / "runs" / "task" / "fleet-jobs" / "job"
    job.mkdir(parents=True)
    document = {
        "status": "waiting",
        "checked_at": 100.0,
        "boards": [{"device": 3, "health": "healthy", "processes": "busy"}],
        "attempts": 2,
        "deadline": 200.0,
    }
    (job / "device-wait.json").write_text(json.dumps(document), encoding="utf-8")

    result = real_subprocess.run(
        [sys.executable, "-B", "-c", bridge.STATUS_READER,
         str(job), str(root), "task", "status"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert json.loads(payload["device-wait.json"]) == document
    assert payload["file_metadata"]["device-wait.json"]["json_valid"] is True
