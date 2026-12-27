"""Validate opt-in operator replacement evidence without importing runtimes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import stat
import sys


def _metric(value):
    return (type(value) in (int, float) and 0 <= value <= sys.float_info.max
            and math.isfinite(value))


def _shape(shape):
    return isinstance(shape, list) and bool(shape) and all(type(v) is int and v > 0 for v in shape)


def validate_contract(spec, change):
    allowed = {"evidence", "require_hit", "require_parity", "max_fallbacks", "max_abs", "max_rel"}
    if (not isinstance(spec,dict) or not isinstance(spec.get("evidence"),str)
            or not spec["evidence"].strip() or set(spec) - allowed):
        raise ValueError(f"change {change} has invalid verification evidence contract")
    for key in ("require_hit","require_parity"):
        if type(spec.get(key,True)) is not bool:
            raise ValueError(f"change {change} verification.{key} must be a boolean")
    if "max_fallbacks" in spec and not _nonnegative_int(spec["max_fallbacks"]):
        raise ValueError(f"change {change} verification.max_fallbacks must be a nonnegative count")
    for key in ("max_abs", "max_rel"):
        if key in spec and not _metric(spec[key]):
            raise ValueError(f"change {change} verification.{key} must be finite and nonnegative")
    if not spec.get("require_parity", True) and {"max_abs", "max_rel"}.intersection(spec):
        raise ValueError(f"change {change} cannot set precision limits with require_parity disabled")


def _fields(pairs):
    record = {}
    for key,value in pairs:
        if key in record:
            raise ValueError("duplicate evidence key")
        record[key] = value
    return record


def _nonnegative_int(value):
    return type(value) is int and value >= 0


def validate(path, change, *, run=None, require_hit=True, require_parity=True,
             max_fallbacks=None, max_abs=0.0, max_rel=0.0):
    """Return a bounded verdict for one change verification JSON file."""
    path = Path(path)
    base = {"change": change, "evidence": str(path), "status": "invalid_evidence"}
    if type(require_hit) is not bool or type(require_parity) is not bool:
        return {**base, "reason":"non_boolean_policy"}
    if max_fallbacks is None and require_hit:
        max_fallbacks = 0
    if ((max_fallbacks is not None and not _nonnegative_int(max_fallbacks))
            or not _metric(max_abs) or not _metric(max_rel)):
        return {**base, "reason": "invalid_verification_limits"}
    base["required"] = dict(hit=require_hit, parity=require_parity, max_fallbacks=max_fallbacks,
                            max_abs=max_abs if require_parity else None, max_rel=max_rel if require_parity else None)
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 1024*1024:
            return {**base, "reason":"invalid_evidence_file"}
        if run is not None and not path.resolve().is_relative_to(Path(run).resolve()):
            return {**base, "reason":"evidence_path_outside_run"}
        with path.open("rb") as stream:
            data = stream.read(1024*1024+1)
        if len(data)>1024*1024:
            return {**base,"reason":"evidence_too_large"}
        raw = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_fields)
    except (OSError, ValueError, RecursionError) as exc:
        return {**base, "reason": f"cannot_read_evidence:{type(exc).__name__}"}
    if (not isinstance(raw, dict) or type(raw.get("schema_version")) is not int or raw["schema_version"] != 1 or
            raw.get("change") != change or (run is not None and raw.get("run") != str(Path(run).resolve()))):
        return {**base, "reason": "schema_or_change_mismatch"}
    if raw.get("environment") == "missing":
        return {**base, "status": "environment_missing", "reason": "replacement_environment_missing"}
    if raw.get("environment") != "ready" or raw.get("status") not in ("passed","completed"):
        return {**base, "reason": "verification_status_not_passed"}
    inputs = raw.get("inputs")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("baseline"), dict) or not isinstance(inputs.get("candidate"), dict):
        return {**base, "reason": "input_contract_missing"}
    baseline, candidate = inputs["baseline"], inputs["candidate"]
    for descriptor in (baseline, candidate):
        if any(not isinstance(descriptor.get(key), str) or not descriptor[key].strip()
               for key in ("format", "dtype")):
            return {**base, "reason": "input_descriptor_invalid"}
        shape = descriptor.get("shape")
        if not _shape(shape):
            return {**base, "reason": "input_shape_invalid"}
        for key in ("weight_shape", "weight_scale_shape", "x_scale_shape"):
            if key in descriptor and not _shape(descriptor[key]):
                return {**base, "reason": f"input_{key}_invalid"}
        if "group_list" in descriptor:
            ends = descriptor["group_list"]
            if (not isinstance(ends, list) or not ends or not all(map(_nonnegative_int, ends))
                    or ends[-1] != shape[0] or any(a > b for a, b in zip(ends, ends[1:]))):
                return {**base, "reason": "input_group_list_invalid"}
        if type(descriptor.get("layout_verified")) is not bool:
            return {**base, "reason": "input_boolean_invalid"}
    for key in ("format", "shape", "dtype", "layout_verified",
                "weight_shape", "group_list", "weight_scale_shape", "x_scale_shape"):
        if baseline.get(key) != candidate.get(key):
            return {**base, "status": "input_mismatch", "reason": f"input_{key}_differs"}
    if not baseline["layout_verified"]:
        return {**base, "status": "input_mismatch", "reason": "input_layout_not_verified"}
    calls = raw.get("calls")
    if not isinstance(calls, dict) or any(not _nonnegative_int(calls.get(key)) for key in ("candidate", "hits", "fallbacks")):
        return {**base, "reason": "call_counters_invalid"}
    if calls["hits"] + calls["fallbacks"] != calls["candidate"]:
        return {**base, "reason": "call_counters_inconsistent"}
    base["calls"] = {key:calls[key] for key in ("candidate","hits","fallbacks")}
    if require_hit and calls["hits"] == 0:
        return {**base, "status": "no_hit", "reason": "candidate_not_hit"}
    if max_fallbacks is not None and calls["fallbacks"] > max_fallbacks:
        return {**base, "status": "excess_fallbacks", "reason": "fallback_limit_exceeded"}
    parity = raw.get("parity")
    if not isinstance(parity, dict) or type(parity.get("passed")) is not bool:
        return {**base, "reason": "parity_evidence_missing"}
    for key in ("max_abs", "max_rel"):
        value = parity.get(key)
        if not _metric(value):
            return {**base, "reason": "parity_metric_invalid"}
    base["parity"] = {key:parity[key] for key in ("passed","max_abs","max_rel")}
    if require_parity and not parity["passed"]:
        return {**base, "status": "precision_mismatch", "reason": "candidate_parity_failed"}
    if require_parity and (parity["max_abs"] > max_abs or parity["max_rel"] > max_rel
                           or parity.get("first_mismatch") is not None):
        return {**base, "status": "precision_mismatch", "reason": "parity_evidence_outside_limits"}
    return {**base,"status":"passed","reason":None}
