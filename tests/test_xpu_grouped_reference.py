"""Offline verification. A real checkout is required only for the integration cases."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from fullnet.analysis import numeric_parity
from fullnet.change_evidence import validate
from fullnet.config import resolve,runtime


ROOT=Path(__file__).resolve().parents[1]
NAME="xpu-grouped-reference"
VERIFY=ROOT/"models/workflow-fixture/changes"/NAME/"verify.py"


def invoke(tmp_path,xpu_root,fault="none"):
    out=tmp_path/"logs"/"xpu-grouped-reference.json"
    subprocess.run([sys.executable,"-X","utf8","-B",str(VERIFY),"--run",str(tmp_path),
                    "--output",str(out),"--xpu-root",str(xpu_root),"--fault",fault],
                   check=True,timeout=90,capture_output=True)
    return out


def test_missing_checkout_is_not_a_device_result(tmp_path):
    json_path=invoke(tmp_path,tmp_path/"absent")
    data=json.loads(json_path.read_text("utf-8"))
    assert data["model_forward"] is False and data["device_kernel"] is False
    assert validate(json_path,NAME,run=tmp_path)["status"]=="environment_missing"


def test_config_resolves_paths_from_the_current_experiment(tmp_path,monkeypatch):
    monkeypatch.setenv("FULLNET_PYTHON",sys.executable)
    monkeypatch.setenv("XPU_KERNELS_ROOT",str(tmp_path/"xpu-kernels"))
    cfg=runtime(resolve(ROOT/"examples/offline/xpu.yaml",ROOT),ROOT,tmp_path)
    spec=cfg["resolved_changes"][0]["spec"]
    assert Path(spec["verification"]["evidence"])==tmp_path/"logs/xpu-grouped-reference.json"
    assert str(tmp_path/"xpu-kernels") in spec["verify_argv"]


@pytest.mark.parametrize("fault",["none","scale"])
def test_real_checkout(tmp_path,fault):
    if "XPU_KERNELS_ROOT" not in os.environ:
        pytest.skip("set XPU_KERNELS_ROOT to run the optional checkout integration")
    src=Path(os.environ["XPU_KERNELS_ROOT"]).resolve()
    evidence=invoke(tmp_path,src,fault)
    data=json.loads(evidence.read_text("utf-8"))
    assert Path(data["loaded_from"]).resolve().is_relative_to(src/"src"/"xpu_kernels")
    assert data["calls"]=={"candidate":1,"hits":1,"fallbacks":0}
    verdict=validate(evidence,NAME,run=tmp_path)
    result=numeric_parity(evidence.with_name("xpu-baseline.json"),
                          evidence.with_name("xpu-candidate.json"),atol=0.,rtol=0.)
    assert result["total_elements"]==2112
    if fault=="scale":
        assert verdict["status"]=="precision_mismatch"
        assert result["total_mismatches"]==1
        assert result["first_mismatch"]["stage"]=="y_scale"
        assert result["first_mismatch"]["index"]==[3,3,1]
        assert data["parity"]["first_mismatch"]["scale_group"]==7
    else:
        assert verdict["status"]=="passed"
        assert result["total_mismatches"]==0
        assert result["first_mismatch"] is None
