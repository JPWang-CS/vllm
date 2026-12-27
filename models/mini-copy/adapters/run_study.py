"""Run the same held-out prompts through five local CPU plans with Fullnet."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys

from fullnet import analysis
from fullnet.config import resolve
from fullnet.execution import plan, run_experiment
from fullnet.store import experiment, name, read_json, rows, write_json

ROOT = Path(__file__).resolve().parents[3]
MODEL = "mini-copy"
VARIANTS = (("torch","fp16",False), ("xpu","fp16",True),
            ("g8","w4g8",True), ("g4","w4g4",True), ("mixed","w4g8-v1",True))
NORMALIZERS = ("torch.nn.functional.rms_norm","xpu_kernels.rms_norm_golden.rms_norm_golden")


def settings(scheme,use_xpu,port):
    config = "cpu-xpu.example.yaml" if use_xpu else "cpu.example.yaml"
    c = resolve(ROOT/"models"/MODEL/"configs"/config,ROOT)
    c["identity"]["scheme"] = c["env"]["MINI_COPY_SCHEME"] = scheme
    c["service"]["argv"][-1] = str(port)
    c["service"]["base_url"] = f"http://127.0.0.1:{port}/v1"
    return c


def inspect_predictions(samples,predictions,scheme,use_xpu):
    """Verify each forward path independently of exact-match scoring."""
    if not samples or len(samples)!=len(predictions):
        raise ValueError("missing predictions")
    expected_bytes = {"fp16":2136,"w4g8":952,"w4g4":1176,"w4g8-v1":992}[scheme]
    answers, wrong, margins = {}, [], {}
    calls = hits = 0
    for sample,p in zip(samples,predictions,strict=True):
        key = sample["id"]
        prompt = sample["prompt"]
        if (p.get("success") is not True or p.get("id")!=key or p.get("sample")!=sample
                or len(prompt)!=3 or any(ch not in "ABCDEFGH" for ch in prompt)
                or p.get("finish_reason")!="stop" or prompt in answers
                or not isinstance(p.get("response"),str) or len(p["response"])!=6
                or any(ch not in "ABCDEFGH" for ch in p["response"])
                or sample["outputs"]!=[prompt*2]):
            raise ValueError(f"invalid or repeated result for {key}")
        trace = p["raw_response"]["mini_copy"]
        if (trace["device"]!="cpu" or trace["scheme"]!=scheme or trace["normalizer"]!=NORMALIZERS[use_xpu]
                or trace["file_bytes"]!=expected_bytes or trace["cache_rows"]!=[3,4,5,6,7,8]):
            raise ValueError(f"wrong forward path for {key}")
        for k,expected in (("forward_steps",6),("prompt_tokens",3),("completion_tokens",6),
                           ("calls",30),("hits",30),("fallbacks",0)):
            if type(trace[k]) is not int or trace[k]!=expected:
                raise ValueError(f"unexpected {k} for {key}")
        pairs = trace["score_top2"]
        tokens = trace["token_top2"]
        if (len(tokens)!=6 or any(len(pair)!=2 or pair[0]!=choice or pair[1]==choice
                                 or pair[1] not in tuple("ABCDEFGH")
                                 for choice,pair in zip(p["response"],tokens))):
            raise ValueError(f"top two choices disagree with the returned text for {key}")
        if len(pairs)!=6 or not all(len(pair)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in pair)
                                   and pair[0]>=pair[1] for pair in pairs):
            raise ValueError(f"invalid top two scores for {key}")
        calls += trace["calls"]
        hits += trace["hits"]
        text = answers[prompt] = p["response"]
        margins[prompt] = [a-b for a,b in pairs]
        if text!=prompt*2:
            wrong.append(dict(prompt=prompt,expected=prompt*2,observed=text))
    return dict(samples=len(answers),exact=len(answers)-len(wrong),wrong=wrong,
                calls=calls,hits=hits,fallbacks=calls-hits,file_bytes=expected_bytes),answers,margins


def deviations(reference,candidate):
    """Only the first different choice still has identical input history."""
    if reference.keys()!=candidate.keys():
        raise ValueError("different prompts")
    results = []
    for prompt,left in reference.items():
        right = candidate[prompt]
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            if a!=b:
                results.append(dict(prompt=prompt,step=i+1,prefix=prompt+left[:i],before=a,after=b))
                break
    return results


def study(prefix,port):
    ids = [name(prefix+"-"+tag) for tag,_,_ in VARIANTS]
    if len(set(ids))!=len(ids) or any(experiment(ROOT,MODEL,ident).exists() for ident in ids):
        raise ValueError("select a new experiment prefix")
    frozen = baseline = baserun = base_margins = None
    results = []
    for ident,(tag,scheme,xpu) in zip(ids,VARIANTS,strict=True):
        run = plan(ROOT,settings(scheme,xpu,port),ident,quality_only=True)
        samples = rows(run/"dataset.jsonl")
        if frozen is not None and samples!=frozen:
            raise ValueError("test prompts changed during study")
        frozen = samples
        run_experiment(ROOT,MODEL,ident)
        report = analysis.report(run)
        pred = rows(run/"raw/predictions.jsonl")
        result,answers,margins = inspect_predictions(samples,pred,scheme,xpu)
        metrics = read_json(run/"results.json")
        if not metrics["protocol_pass"] or metrics["score"] != 100*result["exact"]/len(samples):
            raise ValueError("Fullnet score and replay disagree")
        result.update(scheme=scheme,normalizer=NORMALIZERS[xpu],score=metrics["score"])
        if tag=="torch":
            baseline,baserun,base_margins = answers,run,margins
        if tag=="xpu":
            comparison = analysis.comparison(baserun,run)
            if not comparison["text_match"]:
                raise AssertionError("changing only the RMSNorm implementation changed a completion")
        diffs = deviations(baseline,answers)
        for row in diffs:
            s,i = row["prompt"],row["step"]-1
            row.update(before_margin=base_margins[s][i],after_margin=margins[s][i])
        result.update(reference=ids[0],first_differences=diffs,device="cpu",
                      steps=sum(p["raw_response"]["mini_copy"]["forward_steps"] for p in pred))
        write_json(run/"copy-study.json",result)
        results.append((ident,result))
        print(ident,"exact",result["exact"],"/",result["samples"],"hits",result["hits"],
              "vs baseline",json.dumps(diffs),"report",report.name,flush=True)
    # Keep the comparison in the final candidate's experiment, not in the source tree.
    summary = run/"copy-comparison.md"
    with summary.open("x",encoding="utf-8") as dst:
        dst.write("# 相同提示下的逐词生成\n\n")
        dst.write("每条请求输入三个字母，生成六步。仅统计固定评测集，排除预检和独立短请求。\n\n")
        dst.write("| 运行 | 权重 | 字节 | RMSNorm 命中/调用 | 整条正确 | 误答 |\n|---|---|---:|---:|---:|---|\n")
        for ident,r in results:
            failed = "、".join(v["prompt"]+" → "+v["observed"] for v in r["wrong"]) or "无"
            dst.write(f"| [{ident}](../{ident}/report.md) | {r['scheme']} | {r['file_bytes']} | "
                      f"{r['hits']}/{r['calls']} | {r['exact']}/{r['samples']} | {failed} |\n")
        dst.write("\n## 与原始 FP16 模型首次选词不同的位置\n\n")
        for ident,r in results[1:]:
            if not r["first_differences"]:
                dst.write(f"- {ident} 的全部回答相同。\n")
            for d in r["first_differences"]:
                dst.write(f"- {ident} 读到 {d['prefix']} 后，第 {d['step']} 步由 {d['before']} 变为 "
                          f"{d['after']}。两次前两名的分差分别为 {d['before_margin']:.6f} 和 {d['after_margin']:.6f}。\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--learning-root",type=Path,required=True)
    p.add_argument("--xpu-root",type=Path,required=True)
    p.add_argument("--prefix",default="copy-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    p.add_argument("--port",type=int,default=18339)
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error("choose a loopback port in 1024..65535")
    learning,xpu = a.learning_root.resolve(),a.xpu_root.resolve()
    if not (learning/"courses/quantization/copy80.hex").is_file() or not (xpu/"src/xpu_kernels/rms_norm_golden.py").is_file():
        p.error("missing the course snapshot or xpu-kernels reference")
    os.environ.update(LEARNINGLAB_ROOT=str(learning),XPU_KERNELS_ROOT=str(xpu),
                      FULLNET_PYTHON=sys.executable)
    print(study(a.prefix,a.port))


if __name__=="__main__":
    main()
