"""Explicit CPU check of an external xpu-kernels checkout, before fixture startup."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _write(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)


def _spec(args):
    run = args.run.resolve(strict=True)
    target = args.output.resolve()
    if not target.is_relative_to(run) or target.exists():
        raise ValueError("expected a new evidence file inside this run")
    root = args.xpu_root.resolve()
    entry = root/"src/xpu_kernels/__init__.py"
    if not entry.is_file():
        return run,target,None
    sys.path.insert(0,str(root/"src"))
    return run,target,root


def _describe(values):
    import torch
    x,ends,w,ws,xs = values
    n = w.shape[1]*32
    m,k = x.shape
    layout = (all(t.is_contiguous() and t.device.type=="cpu" for t in values)
              and x.dtype==w.dtype==torch.float8_e4m3fn
              and xs.dtype==ws.dtype==torch.uint8
              and tuple(w.shape)==(len(ends),n//32,k//16,16,32)
              and tuple(xs.shape)==(m,k//64,2)
              and tuple(ws.shape)==(len(ends),k//64,n,2))
    return dict(shape=list(x.shape),format="NZ/E8M0",dtype=str(x.dtype),
                layout_verified=layout,weight_shape=list(w.shape),
                group_list=ends.tolist(),weight_scale_shape=list(ws.shape),
                x_scale_shape=list(xs.shape))


def _stages(result):
    return {key:dict(shape=list(v.shape),dtype=str(v.dtype),comparison="exact",
                     values=v.flatten().tolist())
            for key,v in zip(("y","y_scale"),result,strict=True)}


def run_check(args):
    run,output,root = _spec(args)
    envelope = dict(schema_version=1,run=str(run),change="xpu-grouped-reference",
                    scope="cpu_preflight",model_forward=False,device_kernel=False)
    try:
        if root is None:
            raise ImportError("xpu-kernels checkout missing")
        import torch
        from xpu_kernels import grouped_matmul_activation_quant_workload as workload
        from xpu_kernels import grouped_matmul_activation_quant_golden as reference
        from xpu_kernels import rms_norm_golden as rms
        for module in (workload,reference,rms):
            if not Path(module.__file__).resolve().is_relative_to(root/"src/xpu_kernels"):
                raise ImportError("unexpected xpu module origin")
    except ImportError as exc:
        _write(output,{**envelope,"environment":"missing","status":"unavailable",
                       "reason":type(exc).__name__})
        return

    torch.set_num_threads(1)
    values,baseline,_ = workload.rms_norm_grouped_case()
    original = _describe(values)
    calls = dict(candidate=0,hits=0,fallbacks=0)
    def candidate(*inputs):
        calls["candidate"] += 1
        result = reference.grouped_matmul_activation_quant_cpu(*inputs)
        calls["hits"] += 1
        return result

    trial = candidate(*values)
    if args.fault=="scale":
        trial[1][3,3,1] ^= 1
    mismatch = reference.first_mismatch(trial,baseline,values[1])
    relative = absolute = 0.
    for actual,expected in zip(trial,baseline,strict=True):
        delta = (actual.double()-expected.double()).abs()
        absolute = max(absolute,delta.max().item())
        mask = expected.double()!=0
        if mask.any():
            relative = max(relative,(delta[mask]/expected.double()[mask].abs()).max().item())
    for name,data in (("xpu-baseline",baseline),("xpu-candidate",trial)):
        _write(output.with_name(name+".json"),_stages(data))
    _write(output,{**envelope,"environment":"ready","status":"completed",
                   "inputs":{"baseline":original,"candidate":_describe(values)},
                   "implementation":reference.grouped_matmul_activation_quant_cpu.__name__,
                   "loaded_from":str(Path(reference.__file__).resolve()),
                   "torch":torch.__version__, "calls":calls,
                   "parity":dict(passed=mismatch is None,max_abs=absolute,max_rel=relative,
                                 first_mismatch=mismatch)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--xpu-root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--fault",choices=["none","scale"],default="none")
    args = parser.parse_args()
    run_check(args)


if __name__=="__main__":
    main()
