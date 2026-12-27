import json
from pathlib import Path
import subprocess
import sys

import pytest
from fullnet.change_evidence import validate, validate_contract
from fullnet.config import resolve
from fullnet.execution import plan, run_experiment
from fullnet import analysis


ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT/"models/workflow-fixture/changes/offline-op/verify.py"


def _record(tmp_path,fault="none"):
    output = tmp_path/f"{fault}.json"
    done = subprocess.run([sys.executable,"-B",str(VERIFY),"--output",str(output),
                           "--run",str(tmp_path),"--fault",fault],timeout=20)
    assert done.returncode == (3 if fault=="nonzero" else 0)
    return output


def test_real_fixture_and_negative_paths(tmp_path):
    for fault,status in (("none","passed"),("no-hit","no_hit"),("input","input_mismatch"),
                         ("precision","precision_mismatch"),("invalid","invalid_evidence")):
        file = _record(tmp_path,fault)
        verdict = validate(file,"offline-op",run=tmp_path)
        assert verdict["status"]==status
        if fault=="none":
            data = json.loads(file.read_text(encoding="utf8"))
            assert data["outputs"]["baseline"]==[4.5,9.]
            assert data["inputs"]["candidate"]["shape"]==[2,3]
            assert verdict["calls"]=={"hits":2,"candidate":2,"fallbacks":0}
        if fault=="no-hit":
            assert verdict["calls"]["fallbacks"]==2
    _record(tmp_path,"nonzero")


def test_evidence_identity_and_metrics(tmp_path):
    path = _record(tmp_path)
    data = json.loads(path.read_text(encoding="utf8"))
    def verdict():
        path.write_text(json.dumps(data),encoding="utf8")
        return validate(path,"offline-op",run=tmp_path)["status"]
    assert validate(path,"other",run=tmp_path)["status"]=="invalid_evidence"
    assert validate(path,"offline-op",run=tmp_path/"other")["status"]=="invalid_evidence"
    data["environment"]="missing"
    assert verdict()=="environment_missing"
    data["environment"]="ready"
    data["run"]="different"
    assert verdict()=="invalid_evidence"
    data["run"]=str(tmp_path)
    for k in ("max_abs","max_rel"):
        for bad in (float("nan"),float("inf"),-.1,True,"1.0",10**450):
            data["parity"][k]=bad
            assert verdict()=="invalid_evidence"
        data["parity"][k]=0.
    data["calls"]["candidate"]=3
    assert verdict()=="invalid_evidence"
    data["calls"]["candidate"]=2
    for name in ("baseline","candidate"):
        data["inputs"][name]["layout_verified"]=False
    assert verdict()=="input_mismatch"
    data["inputs"]["candidate"]["shape"]=[2,True]
    assert verdict()=="invalid_evidence"
    path.write_text('{"schema_version":1,"schema_version":1}',encoding="utf8")
    assert validate(path,"offline-op",run=tmp_path)["reason"].startswith("cannot_read")


@pytest.mark.parametrize("item",[None, {}, {"evidence":""}, {"evidence":"valid","require_hit":0},
                                 {"evidence":"valid","require_parity":"false"},
                                 {"evidence":"valid","extra_option":True}])
def test_malformed_contract(item):
    with pytest.raises(ValueError):
        validate_contract(item,"fixture")


def test_verifier_does_not_decide_thresholds(tmp_path, monkeypatch):
    path = _record(tmp_path)
    monkeypatch.chdir(tmp_path)
    data = json.loads(path.read_text(encoding="utf8"))
    def check(**policy):
        path.write_text(json.dumps(data), encoding="utf8")
        return validate(Path(path.name), "offline-op", run=Path("."), **policy)
    assert check()["status"] == "passed"
    data["parity"].update(max_abs=0.5, max_rel=0.125, passed=True)
    assert check()["reason"] == "parity_evidence_outside_limits"
    assert check(max_abs=0.5,max_rel=0.1)["status"] == "precision_mismatch"
    assert check(max_abs=0.5,max_rel=0.125)["status"] == "passed"
    data["parity"].update(max_abs=0, max_rel=0, first_mismatch={"channel":0})
    assert check()["status"] == "precision_mismatch"
    data["parity"].update(first_mismatch=None,passed=False)
    assert check()["status"] == "precision_mismatch"
    assert check(require_parity=False)["required"]["parity"] is False
    data["parity"]["passed"] = True
    data["calls"].update(hits=1,fallbacks=1)
    assert check()["status"] == "excess_fallbacks"
    assert check(max_fallbacks=1)["status"] == "passed"
    data["calls"].update(hits=0,fallbacks=2)
    assert check(max_fallbacks=2)["status"] == "no_hit"
    assert check(require_hit=False)["status"] == "passed"
    assert check(require_hit=False,max_fallbacks=1)["status"] == "excess_fallbacks"


@pytest.mark.parametrize("policy", [
    {"max_fallbacks": True}, {"max_fallbacks": -1}, {"max_fallbacks": 0.5},
    {"max_abs": -1}, {"max_rel": float("inf")}, {"max_abs": False},
    {"require_parity": False, "max_abs": 0},
])
def test_invalid_policy_limits(policy):
    with pytest.raises(ValueError):
        validate_contract({"evidence": "data.json", **policy}, "offline-op")


def test_grouped_layout_typing_and_ends(tmp_path):
    path = _record(tmp_path)
    data = json.loads(path.read_text(encoding="utf8"))
    def check(**fields):
        for desc in data["inputs"].values():
            desc.update(fields)
        path.write_text(json.dumps(data),encoding="utf8")
        return validate(path, "offline-op", run=tmp_path)["status"]
    assert check(group_list=[1,1,2]) == "passed"
    for ends in ([True,2],[1,0,2],[1,1],[-1,2],[],[1.0,2]):
        assert check(group_list=ends) == "invalid_evidence"
    for key in ("weight_shape","weight_scale_shape","x_scale_shape"):
        assert check(group_list=[2],**{key:[True,1]}) == "invalid_evidence"
        assert check(**{key:[1,3]}) == "passed"


def test_evidence_file_size_and_shared_links(tmp_path):
    path = _record(tmp_path)
    oversized = tmp_path / "large.json"
    oversized.write_bytes(b" " * (1024**2+1))
    assert validate(oversized,"offline-op")["reason"] == "invalid_evidence_file"
    linked = tmp_path / "linked.json"
    linked.hardlink_to(path)
    assert validate(linked,"offline-op")["reason"] == "invalid_evidence_file"


def config():
    c = resolve(ROOT/"examples/offline/config.yaml",ROOT)
    from fullnet.config import load
    c["changes"] = ["offline-op"]
    c["resolved_changes"] = [{"name":"offline-op","spec":load(VERIFY.with_name("change.yaml"))}]
    return c


@pytest.mark.parametrize("fault,status",[
    ("no-hit","no_hit"), ("precision","precision_mismatch"), ("nonzero","command_failed"),
    ("stale","invalid_evidence"), ("absent","invalid_evidence"), ("missing-exe","command_failed"),
    ("timeout","command_timeout"),
])
def test_block_before_launch(tmp_path,monkeypatch,fault,status):
    from shutil import copyfile
    monkeypatch.setenv("FULLNET_PYTHON",sys.executable)
    root = tmp_path/"fixture"
    folder = root/"models/workflow-fixture/changes/offline-op"
    folder.mkdir(parents=True)
    copyfile(VERIFY,folder/VERIFY.name)
    copyfile(VERIFY.with_name("change.yaml"),folder/"change.yaml")
    (root/"examples/offline").mkdir(parents=True)
    copyfile(ROOT/"examples/offline/dataset.jsonl",root/"examples/offline/dataset.jsonl")
    c = config()
    contract = c["resolved_changes"][0]["spec"]
    if fault=="absent":
        contract["verify_argv"]=[sys.executable,"-c","pass"]
    elif fault=="missing-exe":
        contract["verify_argv"]=[str(tmp_path/"unknown-tool")]
    elif fault not in ("stale","timeout"):
        contract["verify_argv"] += ["--fault",fault]
    run = plan(root,c,"offline-trial")
    if fault=="stale":
        path = run/"logs/offline-op-verification.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text("pre-existing",encoding="utf-8")
    monkeypatch.setattr("fullnet.execution.check_port",lambda c:None)
    if fault=="timeout":
        def timed_out(*args,**kwargs):
            raise subprocess.TimeoutExpired("fixture",120)
        monkeypatch.setattr("fullnet.execution.subprocess.run",timed_out)
    with pytest.raises((RuntimeError,OSError)):
        run_experiment(root,"workflow-fixture","offline-trial")
    records = [json.loads(line) for line in (run/"change-evidence.jsonl").read_text(encoding="utf8").splitlines()]
    assert [r["status"] for r in records]==[status]
    assert analysis.status(run)["change_preflight"][0]["status"]==status
    assert status in analysis.report(run).read_text(encoding="utf-8")
    actions = (run/"commands.jsonl").read_text(encoding="utf-8") if (run/"commands.jsonl").exists() else ""
    assert not any(json.loads(row).get("phase")=="service" for row in actions.splitlines())
    if fault=="stale":
        assert path.read_text(encoding="utf8")=="pre-existing"
