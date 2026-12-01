import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/fullnet/hixl_resources.py"


def _load():
    spec = importlib.util.spec_from_file_location("hixl_resources_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeAcl:
    def __init__(self, physical=7, map_rc=0, set_rc=0):
        self.reset_calls = []
        self.finalize_calls = 0
        self.aclInit = FakeFunction(lambda _config: 0)
        self.aclrtSetDevice = FakeFunction(lambda _logical: set_rc)

        def map_device(_logical, out):
            out._obj.value = physical
            return map_rc

        self.aclrtGetPhyDevIdByLogicDevId = FakeFunction(map_device)
        self.aclrtResetDevice = FakeFunction(lambda logical: self.reset_calls.append(logical) or 0)
        self.aclFinalize = FakeFunction(lambda: setattr(self, "finalize_calls", self.finalize_calls + 1) or 0)


class FakeHixl:
    def __init__(self, return_code=0):
        setattr(self, "_ZN4hixl17TransLocalCommResEiRN2ge12AscendStringE",
                FakeFunction(lambda _physical, _value: return_code))


class FakeGraph:
    def __init__(self, payload):
        raw = json.dumps(payload).encode()
        setattr(self, "_ZNK2ge12AscendString9GetStringEv",
                FakeFunction(lambda _value: raw))


class Loader:
    def __init__(self, acl, hixl, graph):
        self.libs = {
            "libacl_rt.so": acl,
            "libcann_hixl.so": hixl,
            "libgraph.so": graph,
        }
        self.calls = []

    def __call__(self, path, mode=0):
        self.calls.append((path, mode))
        return self.libs[Path(path).name]


def _cann_tree(tmp_path):
    lib_dir = tmp_path / "cann" / "aarch64-linux" / "lib64"
    lib_dir.mkdir(parents=True)
    for name in ("libacl_rt.so", "libcann_hixl.so", "libgraph.so"):
        (lib_dir / name).write_bytes(b"fake")
    return tmp_path / "cann"


def _loader(payload, *, physical=7, map_rc=0, set_rc=0, transfer_rc=0):
    acl = FakeAcl(physical=physical, map_rc=map_rc, set_rc=set_rc)
    hixl = FakeHixl(return_code=transfer_rc)
    graph = FakeGraph(payload)
    return Loader(acl, hixl, graph), acl


def test_generates_endpoint_with_acl_mapping_and_cleans_context(tmp_path):
    module = _load()
    project = tmp_path / "project"
    (project / "runs").mkdir(parents=True)
    cann = _cann_tree(project)
    loader, acl = _loader({
        "version": "1",
        "net_instance_id": "net-a5",
        "endpoint_list": [{"ip": "10.0.0.1", "port": 10001}],
    })

    result = module.generate_local_comm_resource(
        project, cann, project / "runs" / "job" / "generated" / "hixlep", 7,
        loader=loader,
    )

    target = project / "runs" / "job" / "generated" / "hixlep" / "ub_endpoint_npu_7.json"
    assert result["status"] == "generated"
    assert result["physical_device"] == 7
    assert json.loads(target.read_text()) ["net_instance_id"] == "net-a5"
    assert acl.reset_calls == [0]
    assert acl.finalize_calls == 1


def test_rejects_mapping_mismatch_and_does_not_write_endpoint(tmp_path):
    module = _load()
    project = tmp_path / "project"
    (project / "runs").mkdir(parents=True)
    cann = _cann_tree(project)
    loader, acl = _loader({"version": "1", "net_instance_id": "n", "endpoint_list": [1]}, physical=8)

    with pytest.raises(RuntimeError, match="mismatch"):
        module.generate_local_comm_resource(
            project, cann, project / "runs" / "job" / "hixlep", 7, loader=loader
        )
    assert not (project / "runs" / "job" / "hixlep" / "ub_endpoint_npu_8.json").exists()
    assert acl.reset_calls == [0]
    assert acl.finalize_calls == 1


@pytest.mark.parametrize("payload, message", [
    ({"net_instance_id": "n", "endpoint_list": [1]}, "no version"),
    ({"version": "1", "endpoint_list": [1]}, "no net_instance_id"),
    ({"version": "1", "net_instance_id": "n", "endpoint_list": []}, "no endpoint_list"),
])
def test_rejects_incomplete_runtime_resource(tmp_path, payload, message):
    module = _load()
    project = tmp_path / "project"
    (project / "runs").mkdir(parents=True)
    cann = _cann_tree(project)
    loader, _acl = _loader(payload)

    with pytest.raises(RuntimeError, match=message):
        module.generate_local_comm_resource(
            project, cann, project / "runs" / "job" / "hixlep", 7, loader=loader
        )


def test_rejects_output_outside_project_runs_before_loading_libraries(tmp_path):
    module = _load()
    project = tmp_path / "project"
    (project / "runs").mkdir(parents=True)
    cann = _cann_tree(project)
    loader, _acl = _loader({"version": "1", "net_instance_id": "n", "endpoint_list": [1]})

    with pytest.raises(ValueError, match="HIXL output"):
        module.generate_local_comm_resource(
            project, cann, tmp_path / "outside", 7, loader=loader
        )
    assert loader.calls == []
