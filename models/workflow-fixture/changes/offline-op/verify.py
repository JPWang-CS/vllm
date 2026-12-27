"""Preflight fixture: compare a scalar row dot with a chunked implementation."""
import argparse
import json
import math
from pathlib import Path


INPUT = ((1.,2.,3.),(4.,5.,6.))
WEIGHT = (.5,-1.,2.)


def scalar(row, weight):
    return math.fsum(v*w for v,w in zip(row,weight,strict=True))


def chunk_dot(row, weight, size=2):
    if len(row)!=len(weight):
        raise ValueError("input widths must match")
    return sum(sum(row[j]*weight[j] for j in range(start,min(len(row),start+size)))
               for start in range(0,len(row),size))


def descriptor(rows):
    width = len(rows[0])
    return dict(format="dense",shape=[len(rows),width],dtype="float64",
                layout_verified=all(len(row)==width for row in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fault",choices=("none","no-hit","input","precision","invalid","nonzero"),default="none")
    args = parser.parse_args()
    rows = tuple(row[:2] for row in INPUT) if args.fault=="input" else INPUT
    baseline = [scalar(row,WEIGHT) for row in INPUT]
    hits = fallbacks = 0
    candidate = []
    for row in rows:
        if args.fault=="no-hit":
            candidate.append(scalar(row,WEIGHT))
            fallbacks += 1
        else:
            weight = WEIGHT[:len(row)]
            if args.fault=="precision":
                weight = (weight[0]+.125,*weight[1:])
            candidate.append(chunk_dot(row,weight))
            hits += 1
    gaps = [abs(a-b) for a,b in zip(baseline,candidate,strict=True)]
    payload = dict(schema_version=1,run=str(args.run.resolve()),change="offline-op",
                   status="completed",environment="ready",scope="cpu_preflight",
                   inputs=dict(baseline=descriptor(INPUT),candidate=descriptor(rows)),
                   calls=dict(candidate=len(candidate),hits=hits,fallbacks=fallbacks),
                   outputs=dict(baseline=baseline,candidate=candidate),
                   parity=dict(passed=not any(gaps),max_abs=max(gaps),
                               max_rel=max(err/abs(x) for err,x in zip(gaps,baseline) if x)))
    if args.fault=="invalid":
        payload.pop("calls")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(payload,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return 3 if args.fault=="nonzero" else 0


if __name__=="__main__":
    raise SystemExit(main())
