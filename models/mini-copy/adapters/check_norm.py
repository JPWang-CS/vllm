"""Check five actual prefill calls against the unchanged decoder before service launch."""
import json
import os
from pathlib import Path

import torch
from mini_copy import MiniCopy


def observe(net):
    ref,got = [],[]
    def capture(layer,op,x,weight,y):
        # Replay the native op at exactly the input reached by the candidate.
        baseline = torch.nn.functional.rms_norm(x,(x.shape[-1],),weight,1e-6)
        ref.append((layer,op,x,baseline))
        got.append((layer,op,x,y))
    text,record = net.generate("DGC",1,on_norm=capture)
    order = [(0,"norm1"),(0,"norm2"),(1,"norm1"),(1,"norm2"),(2,"norm1")]
    if [(r[0],r[1]) for r in got] != order or record["calls"] != len(got):
        raise RuntimeError("the prefill did not visit the expected normalization sites")
    return text,record,ref,got


def describe(probes):
    sample = probes[0][2]
    shape = list(sample.shape)
    valid = all(x.dtype==y.dtype==torch.float32 and
                list(x.shape)==list(y.shape)==[1,3,8] and
                x.device.type==y.device.type=="cpu" and x.is_contiguous() and y.is_contiguous()
                for _,_,x,y in probes)
    return dict(shape=shape,format="batch,sequence,hidden",dtype=str(sample.dtype),layout_verified=valid)


def verify(source,scheme,xpu,run):
    if not xpu:
        raise ValueError("the xpu-rmsnorm change requires an explicit xpu-kernels checkout")
    native = MiniCopy(source,scheme=scheme)
    candidate = MiniCopy(source,scheme=scheme,xpu_root=xpu)
    a,_ = native.generate("DGC",1)
    b,calls,ref,got = observe(candidate)
    maximum = relative = 0.
    for (_,_,_,y),(_,_,_,z) in zip(ref,got,strict=True):
        error = (z.double()-y.double()).abs()
        if not torch.isfinite(error).all():
            raise ValueError("nonfinite normalization result")
        maximum = max(maximum,error.max().item())
        nz = y != 0
        if nz.any():
            relative = max(relative,(error[nz]/y[nz].double().abs()).max().item())
    return dict(schema_version=1,change="xpu-rmsnorm",run=str(run.resolve()),
                environment="ready",status="completed",scope="cpu_prefill",scheme=scheme,
                inputs=dict(baseline=describe(ref),candidate=describe(got)),
                calls=dict(candidate=calls["calls"],hits=calls["hits"],fallbacks=calls["fallbacks"]),
                same_next_token=(a==b),
                parity=dict(passed=(a==b),max_abs=maximum,max_rel=relative),
                observed_elements=sum(p[3].numel() for p in ref),
                loaded_from=candidate.origins["rms_norm_golden"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(os.environ["FULLNET_RUN"]).resolve(strict=True)
    result = verify(os.environ["MINI_COPY_SOURCE"],os.environ["MINI_COPY_SCHEME"],
                    os.environ["MINI_COPY_XPU"],folder)
    with (folder/"logs/rmsnorm-check.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,allow_nan=False,indent=2)
