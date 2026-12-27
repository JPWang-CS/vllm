"""The service contract, frozen prompts and coverage checks need no device."""
import copy
from pathlib import Path
import sys

import pytest

from fullnet.store import rows
from fullnet.config import runtime

SOURCE = Path(__file__).resolve().parents[1] / "models/mini-copy"
sys.path.insert(0,str(SOURCE/"adapters"))
try:
    import run_study as study
    from serve import parse_request
finally:
    sys.path.pop(0)


def test_frozen_lesson_split_and_plans():
    import itertools, random
    corpus = ["".join(p) for p in itertools.product("ABCDEFGH",repeat=3)]
    random.Random(17).shuffle(corpus)
    data = rows(SOURCE/"configs/test-prompts.jsonl")
    assert [r["prompt"] for r in data] == corpus[448:]
    assert len({r["id"] for r in data}) == 64
    assert all(r["outputs"]==[r["prompt"]*2] and r["actual_chat_tokens"]==3
               and r["output_tokens"]==6 for r in data)
    for _,scheme,xpu in study.VARIANTS:
        c = study.settings(scheme,xpu,18399)
        assert c["env"]["MINI_COPY_SCHEME"] == c["identity"]["scheme"] == scheme
        assert c["service"]["base_url"]=="http://127.0.0.1:18399/v1"
        assert c["changes"] == (["xpu-rmsnorm"] if xpu else [])
        assert c["service"]["argv"][-1]=="18399"


def test_request_contract():
    req = dict(model="mini-copy",messages=[dict(role="user",content="EDG")],max_tokens=6)
    assert parse_request(req)==("EDG",6)
    for bad in ({"messages":[]},{"messages":[{"role":"user","content":"..."}]},
                {"max_tokens":True},{"max_tokens":7},{"stream":True},{"temperature":.5},
                {"model":"other"},{"top_p":.9}):
        with pytest.raises(ValueError):
            parse_request({**req,**bad})


def test_change_env_selected_by_frozen_plan(tmp_path,monkeypatch):
    monkeypatch.setenv("LEARNINGLAB_ROOT",str(tmp_path/"learning"))
    monkeypatch.setenv("FULLNET_PYTHON",sys.executable)
    monkeypatch.setenv("XPU_KERNELS_ROOT",str(tmp_path/"operators"))
    monkeypatch.setenv("MINI_COPY_XPU","unrelated-session-value")
    for _,scheme,use_xpu in study.VARIANTS:
        spec = study.settings(scheme,use_xpu,18399)
        config = runtime(spec,study.ROOT,tmp_path)
        expected = str(tmp_path/"operators") if use_xpu else ""
        assert config["env"]["MINI_COPY_XPU"] == expected
        if use_xpu:
            contract = config["resolved_changes"][0]["spec"]["verification"]
            assert Path(contract["evidence"]) == tmp_path/"logs/rmsnorm-check.json"


def _score():
    row = dict(id="copy/EDG",prompt="EDG",outputs=["EDGEDG"])
    trace = dict(device="cpu",scheme="w4g8",file_bytes=952,normalizer=study.NORMALIZERS[1],
                 calls=30,hits=30,fallbacks=0,cache_rows=[3,4,5,6,7,8],forward_steps=6,
                 completion_tokens=6,prompt_tokens=3,score_top2=[[3.,1.]]*6,
                 token_top2=[[c,"B"] for c in "EAGEAG"])
    pred = dict(id=row["id"],success=True,response="EAGEAG",sample=row,
                raw_response={"mini_copy":trace},finish_reason="stop")
    return row,pred


def test_match_score_and_changed_prompt_are_separate():
    row,pred = _score()
    result,text,margins = study.inspect_predictions([row],[pred],"w4g8",True)
    assert (result["exact"],result["hits"],margins["EDG"][1])==(0,30,2.0)
    diffs = study.deviations({"EDG":"EDGEDG"},text)
    assert diffs==[dict(prompt="EDG",step=2,prefix="EDGE",before="D",after="A")]
    with pytest.raises(ValueError):
        study.inspect_predictions([row,row],[pred,pred],"w4g8",True)
    with pytest.raises(ValueError):
        study.inspect_predictions([row],[],"w4g8",True)


@pytest.mark.parametrize("field,value",[
    ("hits",29),("device","cuda"),("fallbacks",False),("forward_steps",5),
    ("normalizer",study.NORMALIZERS[0]),("cache_rows",[3,4,5,6,7,9]),
    ("score_top2",[[1.,float("nan")]]*6),("file_bytes",2136),("scheme","w4g4")
])
def test_text_alone_cannot_prove_the_route(field,value):
    row,pred = _score()
    candidate = copy.deepcopy(pred)
    candidate["response"] = "EDGEDG"
    candidate["raw_response"]["mini_copy"]["token_top2"] = [[c,"B"] for c in "EDGEDG"]
    candidate["raw_response"]["mini_copy"][field] = value
    with pytest.raises(ValueError):
        study.inspect_predictions([row],[candidate],"w4g8",True)
