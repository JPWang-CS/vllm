"""Compare saved model stages or position/layer/operator probes. No tensor runtime required."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


def _unique(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON field: {key}")
        record[key] = value
    return record


def _positive_shape(data, name):
    if not isinstance(data, dict):
        raise ValueError(f"invalid stage: {name}")
    shape, values = data.get("shape"), data.get("values")
    if not isinstance(shape, list) or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError(f"invalid shape: {name}")
    if not isinstance(values, list) or math.prod(shape) != len(values):
        raise ValueError(f"shape and value count differ: {name}")
    for field in ("layout", "dtype"):
        if field in data and (not isinstance(data[field], str) or not data[field]
                              or data[field] != data[field].strip()):
            raise ValueError(f"invalid {field}: {name}")
    if data.get("comparison", "close") not in ("close", "exact"):
        raise ValueError(f"invalid comparison: {name}")
    if data.get("value_order", "C") not in ("C","F"):
        raise ValueError(f"invalid value_order: {name}")
    # Dtype describes the exported array, not any intermediate accumulator.
    dtype = data.get("dtype","").removeprefix("torch.")
    if dtype in {"uint8","int8","int16","int32","int64"}:
        width = int(dtype.split("int")[-1])
        lo = 0 if dtype.startswith("u") else -(1 << (width-1))
        hi = lo+(1 << width)-1
        if any(type(v) is not int or not lo<=v<=hi for v in values):
            raise ValueError(f"value outside {dtype} range: {name}")


@dataclass(frozen=True)
class _Stages:
    tensors: dict
    locations: dict
    token_ids: list[int] | None


def _read(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("expected nonempty numerical stages")
    # A legacy stage named 'probes' or 'token_ids' is still a stage, not a trace.
    if not any(isinstance(payload.get(k),list) for k in ("probes","token_ids")):
        for name, tensor in payload.items():
            if not name.strip():
                raise ValueError("empty stage name")
            _positive_shape(tensor,name)
        return _Stages(payload,{},None)

    tokens, probes = payload.get("token_ids"), payload.get("probes")
    if not isinstance(tokens,list) or not tokens or any(type(x) is not int or x<0 for x in tokens):
        raise ValueError("expected nonempty integer token_ids")
    if not isinstance(probes,list) or not probes:
        raise ValueError("missing probes")
    stages, locations = {}, {}
    for probe in probes:
        if not isinstance(probe,dict):
            raise ValueError("each probe must describe one stage")
        pos, layer, op = (probe.get(key) for key in ("position","layer","op"))
        if (type(pos) is not int or not 0<=pos<len(tokens) or type(layer) is not int or layer<0
                or not isinstance(op,str) or not op.strip()):
            raise ValueError("invalid probe position, layer or op")
        key = f"position[{pos}].layer[{layer}].{op}"
        if key in stages:
            raise ValueError(f"duplicate probe: {key}")
        _positive_shape(probe,key)
        stages[key] = probe
        locations[key] = dict(position=pos, layer=layer, op=op)
    return _Stages(stages, locations, tokens)


def _index(offset, shape, order):
    coords = []
    for size in (reversed(shape) if order=="C" else shape):
        offset, coord = divmod(offset, size)
        coords.append(coord)
    return coords[::-1] if order=="C" else coords


def _finite_value(value, context):
    if type(value) not in (int, float):
        raise ValueError(f"expected a numeric value: {context}")
    try:
        return math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"value is outside supported range: {context}") from exc


def _record(value):
    # Keep diagnostic JSON parseable for nonfinite tensor elements.
    if type(value) is int:
        return value
    if not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value>0 else "-inf")
    return value


def _one(name, x, y, atol, rtol):
    for key in ("shape","dtype","layout","comparison","value_order"):
        default = {"comparison":"close","value_order":"C"}.get(key)
        if x.get(key,default) != y.get(key,default):
            raise ValueError(f"{key} differs: {name}")
    shape = x["shape"]
    mode = x.get("comparison","close")
    order = x.get("value_order","C")
    count = nonfinite = 0
    first = worst = None
    max_abs = max_rel = 0.
    for i, (ref, got) in enumerate(zip(x["values"], y["values"], strict=True)):
        ok = _finite_value(ref,name) & _finite_value(got,name)
        if ok:
            error = abs(got-ref)
            limit = 0. if mode=="exact" else atol+rtol*abs(ref)
            if not math.isfinite(limit):
                raise ValueError(f"tolerance overflow: {name}")
            if error>max_abs:
                max_abs, worst = error, i
            if ref != 0:
                max_rel = max(max_rel, error/abs(ref))
            if error<=limit:
                continue
        else:
            nonfinite += 1
            error = limit = None
        count += 1
        if first is None:
            first = dict(flat_index=i,index=_index(i,shape,order),
                         reference=_record(ref),candidate=_record(got),
                         abs_error=_record(error) if ok else None,limit=limit,
                         reason="tolerance" if ok else "nonfinite")
    return dict(stage=name,passed=count==0,elements=len(x["values"]),mismatches=count,
                comparison=mode,shape=shape,nonfinite=nonfinite,
                max_abs=_record(max_abs), max_rel_nonzero=_record(max_rel),
                dtype=x.get("dtype"),layout=x.get("layout"),value_order=order,
                max_abs_index=None if worst is None else _index(worst,shape,order),
                first_mismatch=first)


def numeric_parity(reference, candidate, atol, rtol):
    """Use the reference stage order, independent of candidate serialization order."""
    for v in (atol,rtol):
        if not _finite_value(v,"tolerance") or v < 0:
            raise ValueError("tolerances must be finite and nonnegative")
    a, b = _read(reference), _read(candidate)
    if Path(reference).samefile(candidate):
        raise ValueError("reference and candidate point to the same file")
    if a.token_ids != b.token_ids:
        raise ValueError("different token_ids or mixed trace and stage formats")
    if a.tensors.keys()!=b.tensors.keys():
        missing = next((k for k in a.tensors if k not in b.tensors),None)
        extra = next((k for k in b.tensors if k not in a.tensors),None)
        raise ValueError(f"numerical stages differ: missing={missing}, extra={extra}")
    first, results = None, []
    for name, x in a.tensors.items():
        result = _one(name,x,b.tensors[name],atol,rtol)
        if name in a.locations:
            result["probe"] = a.locations[name]
        results.append(result)
        if first is None and not result["passed"]:
            first = {"stage":name, **a.locations.get(name,{}), **result["first_mismatch"]}
    return dict(passed=first is None,atol=atol,rtol=rtol,stages=results,
                reference=str(Path(reference).resolve()),candidate=str(Path(candidate).resolve()),
                positions=len(a.token_ids) if a.token_ids is not None else None,
                total_elements=sum(r["elements"] for r in results),
                total_mismatches=sum(r["mismatches"] for r in results),first_mismatch=first)
