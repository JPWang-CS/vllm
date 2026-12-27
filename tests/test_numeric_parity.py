import copy
import json
import math

import pytest

from fullnet.analysis import numeric_parity
from fullnet.cli import main


def pair(tmp_path, a, b):
    paths = [tmp_path/"ref.json", tmp_path/"cand.json"]
    for obj,path in zip((a,b),paths):
        path.write_text(json.dumps(obj),encoding="utf-8")
    return paths


def test_first_wrong_coordinate_distinct_from_maximum(tmp_path):
    x = {"norm":{"shape":[2,2,2],"values":[1.]*8},"logits":{"shape":[2],"values":[3.,4.]}}
    y = copy.deepcopy(x)
    y["norm"]["values"][2] = 1.125
    y["norm"]["values"][7] = 2.
    y["logits"]["values"][0] = -1.
    ref,cand = pair(tmp_path,x,dict(reversed(list(y.items()))))
    report = numeric_parity(ref,cand,.01,.01)
    assert not report["passed"] and report["total_mismatches"] == 3
    assert report["first_mismatch"]["stage"]=="norm"
    assert report["first_mismatch"]["index"]==[0,1,0]
    assert report["stages"][0]["max_abs_index"]==[1,1,1]
    assert report["stages"][0]["max_abs"]==1.


def test_probe_addressing_and_integer_code_comparison(tmp_path):
    row = dict(position=2,layer=1,op="scale",shape=[1,2],dtype="uint8",comparison="exact",values=[118,119])
    x = {"token_ids":[1,4,3],"probes":[row,{**row,"op":"y","comparison":"close"}]}
    y = copy.deepcopy(x)
    y["probes"].reverse()
    for p in y["probes"]:
        p["values"]=[118,120]
    r = numeric_parity(*pair(tmp_path,x,y),100.,1.)
    assert r["total_mismatches"]==1
    first = r["first_mismatch"]
    assert (first["position"],first["layer"],first["op"],first["index"])==(2,1,"scale",[0,1])
    assert first["limit"]==0.
    y["token_ids"][0]=2
    with pytest.raises(ValueError,match="token_ids"):
        numeric_parity(*pair(tmp_path,x,y),0.,0.)
    x["probes"].append(row)
    with pytest.raises(ValueError,match="duplicate"):
        numeric_parity(*pair(tmp_path,x,x),0.,0.)


@pytest.mark.parametrize("number",[math.inf,-math.inf,math.nan])
def test_nonfinite_is_not_evidence_of_equality(tmp_path,number):
    x={"scores":{"shape":[],"values":[number]}}
    r=numeric_parity(*pair(tmp_path,x,x),0.,1.)
    assert r["total_mismatches"]==1
    assert r["stages"][0]["nonfinite"]==1
    assert r["first_mismatch"]["index"]==[]
    assert r["first_mismatch"]["reason"]=="nonfinite"
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("shape,values",[
    ([True],[0]), ([-1,-1],[0]), ([1.],[0]), ([0],[]), ([2],[1]), ([1],[False]),
    ([1],["1"]), ("1",[0]), (None,[0]), ([1],[[1.]])])
def test_malformed_numeric_data(tmp_path,shape,values):
    x = {"weights":{"shape":shape,"values":values}}
    with pytest.raises(ValueError):
        numeric_parity(*pair(tmp_path,x,x),0.,0.)


def test_no_duplicate_fields_or_unbounded_tolerance(tmp_path):
    p=tmp_path/"sample.json"
    p.write_text('{"s":{"shape":[1],"shape":[2],"values":[1,2]}}',encoding="utf-8")
    with pytest.raises(ValueError,match="duplicate"):
        numeric_parity(p,p,0.,0.)
    for tolerance in (-.1,math.inf,math.nan,True):
        with pytest.raises(ValueError,match="tolerance"):
            numeric_parity(p,p,tolerance,0.)


def test_cli_matches_threshold_and_reports_first_index(tmp_path,capsys):
    a={"s":{"shape":[2],"values":[0.,2.]}}
    b={"s":{"shape":[2],"values":[.125,2.25]}}
    ref,cand=pair(tmp_path,a,b)
    args=["parity","--reference",str(ref),"--candidate",str(cand),"--atol","0.125","--rtol"]
    assert main([*args,"0.0625"])==0
    assert json.loads(capsys.readouterr().out)["first_mismatch"] is None
    assert main([*args,"0."])==1
    result=json.loads(capsys.readouterr().out)
    assert result["first_mismatch"]["index"]==[1]
    assert result["stages"][0]["max_rel_nonzero"]==.125
    with pytest.raises(SystemExit) as failure:
        main([*args,"inf"])
    assert failure.value.code==2


@pytest.mark.parametrize("attribute",["dtype","layout","comparison","value_order"])
def test_metadata_must_agree_when_present(tmp_path,attribute):
    a={"x":{"shape":[1],"values":[1]}}
    b=copy.deepcopy(a)
    b["x"][attribute]="F" if attribute=="value_order" else "exact"
    with pytest.raises(ValueError,match=attribute):
        numeric_parity(*pair(tmp_path,a,b),0.,0.)


def test_identical_basenames_report_distinct_files(tmp_path):
    paths = [tmp_path / part / "trace.json" for part in ("left", "right")]
    for path in paths:
        path.parent.mkdir()
        path.write_text('{"x":{"shape":[1],"values":[0]}}', encoding="utf8")
    result = numeric_parity(*paths, 0, 0)
    assert (result["reference"], result["candidate"]) == tuple(str(p.resolve()) for p in paths)


@pytest.mark.parametrize("dtype", [" uint8 ", "torch.int8 ", " int16"])
def test_dtype_whitespace_is_an_invalid_descriptor(tmp_path,dtype):
    row = {"x": {"shape":[1], "dtype":dtype, "values":[300]}}
    with pytest.raises(ValueError,match="dtype"):
        numeric_parity(*pair(tmp_path,row,row),0.,0.)


def test_column_major_and_legacy_shape_guards(tmp_path):
    a={"weights":{"shape":[2,3],"values":[0]*6,"value_order":"F","dtype":"uint8"}}
    b=copy.deepcopy(a)
    b["weights"]["values"][2]=11
    names=pair(tmp_path,a,b)
    result=numeric_parity(*names,0.,0.)
    assert result["first_mismatch"]["index"]==[0,1]
    assert result["stages"][0]["value_order"]=="F"
    with pytest.raises(ValueError,match="same file"):
        numeric_parity(names[0],names[0],0.,0.)
    for invalid in (256,-1,1.1,False):
        b["weights"]["values"][2]=invalid
        with pytest.raises(ValueError,match="uint8"):
            numeric_parity(*pair(tmp_path,a,b),0.,0.)
    plain={"norm":{"shape":[1],"values":[1.]}}
    for other,reason in (({"logits":plain["norm"]},"stages differ"),
                         ({"norm":{"shape":[],"values":[1.]}},"shape"),
                         ({"token_ids":[0],"probes":[dict(position=0,layer=0,op="norm",shape=[1],values=[1.])]},"token_ids")):
        with pytest.raises(ValueError,match=reason):
            numeric_parity(*pair(tmp_path,plain,other),0.,0.)
    with pytest.raises(ValueError,match="overflow"):
        numeric_parity(*pair(tmp_path,plain,plain),1.e308,1.e308)


def test_rank_zero_scalar_is_one_number(tmp_path):
    a = {"loss":{"shape":[],"values":[1.]}}
    assert numeric_parity(*pair(tmp_path,a,a),0,0)["total_elements"] == 1
    b = {"loss":{"shape":[],"values":[2.]}}
    assert numeric_parity(*pair(tmp_path,a,b),0,0)["first_mismatch"]["index"] == []
    for values in ([],[1.,2.]):
        b["loss"]["values"] = values
        with pytest.raises(ValueError,match="shape"):
            numeric_parity(*pair(tmp_path,b,b),0,0)


@pytest.mark.parametrize("bad", [{"position":1},{"position":-1},{"layer":-1},{"op":" "},{"op":False}])
def test_only_well_addressed_probes(tmp_path,bad):
    row = dict(position=0,layer=0,op="x",shape=[1],values=[2.])
    obj={"token_ids":[3],"probes":[{**row,**bad}]}
    with pytest.raises(ValueError,match="invalid probe"):
        numeric_parity(*pair(tmp_path,obj,obj),0.,0.)
