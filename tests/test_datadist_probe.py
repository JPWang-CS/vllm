import importlib.util
import json
from pathlib import Path
import threading
import urllib.request

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/fullnet/datadist_probe.py"


def _load():
    spec = importlib.util.spec_from_file_location("datadist_probe_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Status:
    name = "LLM_SUCCESS"


class FakeCluster:
    def __init__(self):
        self.remote_cluster_id = None
        self.remote_role_type = None
        self.local = []
        self.remote = []

    def append_local_ip_info(self, host, port):
        self.local.append((host, port))

    def append_remote_ip_info(self, host, port):
        self.remote.append((host, port))


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return [self.values]

    def cpu(self):
        return self


class FakeTorch:
    class npu:
        syncs = 0

        @classmethod
        def synchronize(cls):
            cls.syncs += 1


class FakeCacheManager:
    def __init__(self, destination=None, values=None):
        self.destination = destination
        self.values = values
        self.calls = []
        self.events = []

    def pull_cache(self, key, cache, size, tensor_num_per_layer):
        self.events.append("pull")
        self.calls.append((key, cache, size, tensor_num_per_layer))
        if self.values is not None:
            self.destination.values = list(self.values)


class FakeDataDist:
    def __init__(self, statuses=(Status(),), values=None):
        self.statuses = statuses
        self.cache_manager = FakeCacheManager(values=values)
        self.cluster = None
        self.events = []
        self.cache_manager.events = self.events

    def link_clusters(self, clusters, timeout):
        self.events.append("link")
        self.cluster = clusters[0]
        return Status(), list(self.statuses)

    def unlink_clusters(self, clusters, timeout):
        self.events.append("unlink")
        return Status(), [Status()]


def metadata(module, case="case-1"):
    return {"case_id": case, "cluster_id": 0, "cache_id": 9,
            "host": "producer", "kv_port": 23100,
            "local_host": "consumer", "local_kv_port": 23200,
            "shape": module.SHAPE, "dtype": module.DTYPE_NAME}


def test_consumer_transfer_requires_link_success_and_exact_values():
    module = _load()
    destination = FakeTensor([])
    engine = FakeDataDist(values=range(module.ELEMENTS))
    engine.cache_manager.destination = destination
    result = module.consumer_transfer(
        engine, metadata(module), object(), destination, FakeTorch,
        FakeCluster, lambda cluster, cache, batch: (cluster, cache, batch), "case-1")
    assert result["status"] == "passed"
    assert engine.cluster.remote_cluster_id == 0
    assert engine.cluster.remote == [("producer", 23100)]
    assert engine.cache_manager.calls[0][2:] == (module.BYTES, 1)
    assert engine.events == ["link", "pull", "unlink"]


def test_consumer_transfer_rejects_failed_link_and_wrong_values():
    module = _load()
    destination = FakeTensor([])
    failed = FakeDataDist(statuses=("FAILED",), values=range(module.ELEMENTS))
    with pytest.raises(module.ProbeError, match="link_clusters"):
        module.consumer_transfer(
            failed, metadata(module), object(), destination, FakeTorch,
            FakeCluster, lambda cluster, cache, batch: None, "case-1")

    wrong = FakeDataDist(values=[0] * module.ELEMENTS)
    wrong.cache_manager.destination = destination
    with pytest.raises(module.ProbeError, match="values differ"):
        module.consumer_transfer(
            wrong, metadata(module), object(), destination, FakeTorch,
            FakeCluster, lambda cluster, cache, batch: None, "case-1")
    assert wrong.events == ["link", "pull", "unlink"]


def test_metadata_case_shape_dtype_and_path_contract(tmp_path):
    module = _load()
    project = tmp_path / "project"
    runs = project / "runs"
    runs.mkdir(parents=True)
    endpoint = runs / "job" / "generated" / "hixlep" / "ub_endpoint_npu_4.json"
    endpoint.parent.mkdir(parents=True)
    endpoint.write_text(json.dumps({"version": "1", "net_instance_id": "superpod_12",
                                    "endpoint_list": [{"id": 1}]}), encoding="utf-8")
    _project, resolved_endpoint, output = module._validate_args(
        project, "consumer", "consumer", "producer", 23001, 23200,
        endpoint, runs / "job" / "communication-preflight.json", "case-1", 600)
    assert resolved_endpoint == endpoint.resolve()
    assert output == (runs / "job" / "communication-preflight.json").resolve()
    assert module.validate_metadata(metadata(module), "case-1")["cache_id"] == 9
    with pytest.raises(module.ProbeError, match="case_id"):
        module.validate_metadata(metadata(module, "other"), "case-1")
    with pytest.raises(ValueError, match="project/runs"):
        outside_endpoint = tmp_path / "outside.json"
        outside_endpoint.write_text(endpoint.read_text(), encoding="utf-8")
        module._validate_args(project, "consumer", "consumer", "producer", 23001,
                              23200, outside_endpoint, output,
                              "case-1", 600)


def test_producer_http_requires_matching_done_case(tmp_path):
    module = _load()
    event = threading.Event()
    state = {}
    server = module._producer_server(
        "127.0.0.1", 0, metadata(module), "case-1", event, state)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/metadata") as response:
            received = json.loads(response.read())
        assert received["case_id"] == "case-1"
        request = urllib.request.Request(
            base + "/done", data=json.dumps({"case_id": "wrong", "status": "passed"}).encode(),
            method="POST", headers={"Content-Type": "application/json"})
        with pytest.raises(Exception):
            urllib.request.urlopen(request)
        assert not event.is_set()
        request = urllib.request.Request(
            base + "/done", data=json.dumps({
                "case_id": "case-1", "status": "passed", "cluster_id": 0,
                "cache_id": 9, "elements": module.ELEMENTS, "bytes": module.BYTES,
            }).encode(),
            method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            assert response.status == 200
        assert event.wait(1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_port_gate_rejects_live_listener_and_accepts_closed_http_server():
    module = _load()
    event = threading.Event()
    state = {}
    server = module._producer_server(
        "127.0.0.1", 0, metadata(module), "case-1", event, state)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        with pytest.raises(module.ProbeError, match="still occupied"):
            module._assert_port_free("127.0.0.1", port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    module._assert_port_free("127.0.0.1", port)
