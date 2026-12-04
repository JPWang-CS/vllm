"""Portable PanGu training command preparation and per-rank evidence checks (stdlib)."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or outside run directory: {name}")
    return path


def prepare(config):
    source = Path(config["source_root"]).resolve()
    if not (source / "launch.py").is_file():
        raise ValueError("source_root must contain the real launch.py")
    ranks = config["profile_ranks"]
    world = config["world_size"]
    if not ranks or len(set(ranks)) != len(ranks) or any(type(r) is not int or not 0 <= r < world for r in ranks):
        raise ValueError("profile_ranks must contain unique global ranks in world_size")
    start, end = config["profile_step_start"], config["profile_step_end"]
    if not 0 <= start < end or config["train_steps"] < end + 1:
        raise ValueError("Training must cover skip_first + warmup(1) + active: at least end+1 steps")
    if config.get("profile_with_stack") or config.get("dynamic_profile"):
        raise ValueError("This workflow uses static profiling without stack")
    argv = config["launch_args"]
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise ValueError("launch_args must be an explicit argument list checked against source")
    if "--no-profile" in argv or "--inference" in argv:
        raise ValueError("Training profiling requires profile enabled and training mode")
    for name in ("data_path", "tokenizer_path", "environment_entry"):
        if not Path(config[name]).exists():
            raise ValueError(f"Missing {name}")
    if not Path(config["python"]).is_file():
        raise ValueError("python must name the selected environment interpreter")
    return {"cwd": str(source), "argv": [config["python"], "launch.py", *argv],
            "schedule": {"skip_first": start, "warmup": 1, "active": end-start, "repeat": 1},
            "expected_ranks": ranks, "status": "PREPARED",
            "required_checks": ["effective recipe equals declared profile settings", "healthy idle authorized devices", "project output paths and environment"]}


def union_duration(intervals):
    total, right = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0, end-max(start, right))
        right = max(right, end)
    return total


def verify(config, manifest, root):
    if manifest.get("training_exit_code") != 0 or manifest.get("completed_steps", 0) < config["train_steps"]:
        raise ValueError("Training did not complete requested steps")
    inside(root, manifest["training_log"])
    records = manifest["ranks"]
    if sorted(r["global_rank"] for r in records) != sorted(config["profile_ranks"]):
        raise ValueError("Missing or duplicated target ranks")
    result = []
    for rank in records:
        for field in ("host", "local_rank", "device", "profile_steps", "trace", "operator_csv"):
            if field not in rank:
                raise ValueError(f"Missing {field}")
        # schedule warmup consumes one step after skip_first; steps here are one-based completed steps.
        expected = set(range(config["profile_step_start"]+2, config["profile_step_end"]+2))
        if set(rank["profile_steps"]) != expected:
            raise ValueError("Captured step coverage differs from static schedule")
        trace = read(inside(root, rank["trace"]))
        events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
        compute, communication = [], []
        for event in events:
            if event.get("ph") != "X" or event.get("dur", 0) <= 0:
                continue
            cat = str(event.get("cat", "")).lower()
            if cat in ("kernel", "npu_kernel", "aicore", "aivector"):
                compute.append((float(event["ts"]), float(event["ts"])+float(event["dur"])))
            elif cat in ("communication", "hccl"):
                communication.append((float(event["ts"]), float(event["ts"])+float(event["dur"])))
        if not compute:
            raise ValueError("No positive-duration device compute events; inspect official export categories")
        with inside(root, rank["operator_csv"]).open(encoding="utf-8-sig", newline="") as handle:
            if not any(any(str(v).strip() for v in row.values()) for row in csv.DictReader(handle)):
                raise ValueError("Empty or header-only operator export")
        result.append({"global_rank": rank["global_rank"], "device": rank["device"],
                       "kernel_duration_sum_us": sum(b-a for a, b in compute),
                       "compute_union_us": union_duration(compute),
                       "communication_union_us": union_duration(communication),
                       "axis": "rank-local; clocks not calibrated"})
    return {"status": "VERIFIED_MANIFEST", "ranks": result,
            "note": "Rank/device/step bindings require original profiler metadata and training-log review."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--run")
    args = parser.parse_args()
    try:
        config = read(args.config)
        value = prepare(config) if args.action == "prepare" else verify(config, read(args.manifest), Path(args.run).resolve())
        print(json.dumps(value, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
