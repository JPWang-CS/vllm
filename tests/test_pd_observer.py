import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
OBSERVER_SOURCE = ROOT / "src/fullnet/pd_observer.py"
METHODS = ROOT / "tests/fixtures/pd_connector_methods.json"


def _load_observer():
    spec = importlib.util.spec_from_file_location("pd_observer_test", OBSERVER_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _real_method_module(tmp_path):
    methods = json.loads(METHODS.read_text(encoding="utf-8-sig"))
    producer = textwrap.indent(textwrap.dedent("\n".join(
        methods["PrefillWorker._task_cnnt_manager"])), "    ")
    consumer = textwrap.indent(textwrap.dedent("\n".join(
        methods["DecodeWorker._pull_kv"])), "    ")
    source = "\n".join([
        "import queue, time",
        "class PrefillWorker:",
        producer,
        "class DecodeWorker:",
        consumer,
        "class SchemePull:",
        "    pass",
        "",
    ])
    path = tmp_path / "real_connector_fixture.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("llmdatadist_connector_v1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CounterSink:
    def __init__(self):
        self.events = []

    def __call__(self, name, _documentation, labels):
        if labels is not None:
            self.events.append((name, dict(labels)))
        return True


class ImmediateFuture:
    def __init__(self, error=None):
        self.error = error

    def add_done_callback(self, callback):
        callback(self)

    def exception(self):
        return self.error


class ImmediateExecutor:
    def __init__(self, error=None):
        self.error = error

    def submit(self, callback):
        try:
            callback()
            return ImmediateFuture()
        except Exception as exc:  # connector callback handles this path
            return ImmediateFuture(exc)


def _install_consumer_scheme(module, target=None):
    class FakeScheme:
        SKIP_BLOCK_ID = [-1, 0]

        def __init__(self, _params, _layers):
            self.target = target or SimpleNamespace(p_blocks=[11], d_blocks=[22], layer_ids=None)

        def targets(self):
            return {"tcp://worker:1234": self.target}

        def done(self):
            return "tcp://prefill:4321", "req-1", 1

    module.SchemePull = FakeScheme


def _prepare_consumer(module, *, ok=True):
    class Manager:
        def register(self, _value):
            return [0]

        def pull_blocks(self, *_args):
            return ok

    worker = module.DecodeWorker()
    worker.manager = Manager()
    worker.pull_done = Queue()
    worker.send_pull_done = Queue()
    worker._invalid_lock = __import__("threading").Lock()
    worker._invalid_block_ids = set()
    worker.executor = ImmediateExecutor()
    worker._pull_kv("req-1", {"ignored": True})
    return worker


def test_real_installed_method_shapes_patch_and_success_records_pure_host_port(tmp_path, monkeypatch):
    observer = _load_observer()
    module = _real_method_module(tmp_path)
    sink = CounterSink()
    monkeypatch.setattr(observer, "_inc", sink)

    _install_consumer_scheme(module)
    module.logger = SimpleNamespace(error=lambda *_args, **_kwargs: None)
    module.kv_transfer = SimpleNamespace(record_failure=lambda *_args, **_kwargs: None)
    observer.patch_connector_module(module)
    worker = _prepare_consumer(module, ok=True)

    assert worker.pull_done.get_nowait() == "req-1"
    assert sink.events == [
        (observer.PULL_COUNTER, {
            "prefill_req_id": "req-1",
            "parts": "1",
            "ack_addr": "prefill:4321",
        })
    ]


def test_consumer_failed_pull_does_not_count_even_when_failed_blocks_empty(tmp_path, monkeypatch):
    observer = _load_observer()
    module = _real_method_module(tmp_path)
    sink = CounterSink()
    monkeypatch.setattr(observer, "_inc", sink)

    _install_consumer_scheme(module)
    module.logger = SimpleNamespace(error=lambda *_args, **_kwargs: None)
    module.kv_transfer = SimpleNamespace(record_failure=lambda *_args, **_kwargs: None)
    observer.patch_connector_module(module)
    worker = _prepare_consumer(module, ok=False)

    assert worker.pull_done.get_nowait() == "req-1"
    assert sink.events == []


def test_consumer_all_skip_blocks_do_not_count(tmp_path, monkeypatch):
    observer = _load_observer()
    module = _real_method_module(tmp_path)
    sink = CounterSink()
    monkeypatch.setattr(observer, "_inc", sink)

    _install_consumer_scheme(
        module,
        target=SimpleNamespace(p_blocks=[-1], d_blocks=[0], layer_ids=None),
    )
    module.logger = SimpleNamespace(error=lambda *_args, **_kwargs: None)
    module.kv_transfer = SimpleNamespace(record_failure=lambda *_args, **_kwargs: None)
    observer.patch_connector_module(module)
    _prepare_consumer(module, ok=True)

    assert sink.events == []


def test_producer_callback_counts_only_actual_ok_parts_one(tmp_path, monkeypatch):
    observer = _load_observer()
    module = _real_method_module(tmp_path)
    sink = CounterSink()
    monkeypatch.setattr(observer, "_inc", sink)

    class Server:
        def addr(self):
            return "tcp://producer:5432"

        def handle(self, **_kwargs):
            return None

    captured = {}
    server_ref = {}

    class CaptureServer(Server):
        def handle(self, **kwargs):
            captured.update(kwargs)
            self.owner.looping = False

    def make_server(_addr):
        server = CaptureServer()
        server.owner = server_ref["worker"]
        return server

    module.SimpleServer = make_server
    module.get_local_ip = lambda: "producer"
    module.time = SimpleNamespace(sleep=lambda _seconds: None)
    observer.patch_connector_module(module)
    worker = module.PrefillWorker()
    server_ref["worker"] = worker
    worker.looping = True
    worker.POLL_INTERVAL = 0
    worker.send_done = Queue()
    feedback = Queue()
    worker._task_cnnt_manager(feedback)
    on_pull_done = captured["pull_done"]
    assert on_pull_done({"req_id": "req-2", "parts": 1}) == {"pull_done": "ok"}
    assert on_pull_done({"req_id": "req-3", "parts": 2}) == {"pull_done": "ok"}
    assert sink.events == [
        (observer.ACK_COUNTER, {
            "prefill_req_id": "req-2",
            "parts": "1",
            "ack_addr": "producer:5432",
        })
    ]


def test_source_shape_mismatch_fails_closed():
    observer = _load_observer()
    with pytest.raises(RuntimeError, match="task_pull_kv"):
        observer._consumer_transform(__import__("ast").parse(
            "def _pull_kv(self, req_id, params):\n    return None\n"
        ))


def test_patch_loader_receipt_proves_actual_module_patch(tmp_path, monkeypatch):
    observer = _load_observer()
    module = _real_method_module(tmp_path)
    receipt = tmp_path / "pd-observer-hook-receipt.json"
    monkeypatch.setenv("FULLNET_PD_OBSERVER_RECEIPT", str(receipt))

    class Loader:
        def exec_module(self, value):
            return None

    observer._PatchLoader(Loader()).exec_module(module)
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert record == {"status": "patched", "stage": "patched",
                      "module": module.__name__, "pid": os.getpid()}


def test_prepare_environment_sets_private_multiprocess_dir_and_real_cross_process_counter(
    tmp_path, monkeypatch
):
    observer = _load_observer()
    project = tmp_path / "project"
    job = project / "runs" / "communication-job"
    (project / "src").mkdir(parents=True)
    job.mkdir(parents=True)
    # The subprocess needs the local package and the metrics dependency.
    import prometheus_client
    env = observer.prepare_observer_environment({"PYTHONPATH": os.pathsep.join(
        [str(ROOT / "src"), str(Path(prometheus_client.__file__).resolve().parent.parent)]
    )}, project, job)
    multiproc_dir = Path(env["PROMETHEUS_MULTIPROC_DIR"])
    assert multiproc_dir.is_dir()

    child_code = (
        "from fullnet.pd_observer import _inc, PULL_COUNTER; "
        "_inc(PULL_COUNTER, 'test', {'prefill_req_id':'req-mp', 'parts':'1', "
        "'ack_addr':'producer:23100'})"
    )
    child_env = dict(os.environ)
    child_env.update(env)
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-B", "-c", child_code],
            env=child_env, capture_output=True, text=True,
        )
        assert completed.returncode == 0, completed.stderr

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(multiproc_dir))
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    samples = [sample for family in registry.collect() for sample in family.samples
               if sample.name == "kv_pull_completed_requests_total"]
    assert len(samples) == 1
    assert samples[0].labels == {
        "prefill_req_id": "req-mp", "parts": "1", "ack_addr": "producer:23100"
    }
    assert samples[0].value == 2.0
