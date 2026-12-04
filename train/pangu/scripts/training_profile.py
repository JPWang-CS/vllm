"""Portable PanGu training command preparation and per-rank evidence checks (stdlib)."""
import argparse
import csv
import json
import shlex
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
    mode = config.get("mode", "profile")
    if mode not in ("environment", "smoke", "profile"):
        raise ValueError("mode must be environment, smoke or profile")
    if not Path(config["environment_entry"]).is_file() or not Path(config["python"]).is_file():
        raise ValueError("Select existing environment entry and Python")
    argv = config.get("launch_args", [])
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        raise ValueError("launch_args must be an explicit argument list")
    seen = set()
    for arg in argv:
        if arg.startswith("--"):
            key = arg.split("=", 1)[0]
            canonical = "--" + key[5:] if key.startswith("--no-") else key
            if canonical in seen:
                raise ValueError(f"Duplicate or conflicting option: {key}")
            seen.add(canonical)
    managed = {"--train-iters", "--data-url", "--tokenizer-model", "--obs-save-path",
               "--profile", "--profile-ranks", "--profile-step-start", "--profile-step-end",
               "--profile-with-stack", "--dynamic-profile", "--remove-arguments", "--inference"}
    if mode != "environment" and seen & managed:
        raise ValueError(f"Use declared fields for managed options: {sorted(seen & managed)}")
    schedule, expected, required = None, [], {}
    if mode == "environment":
        argv = ["--help"]
    else:
        if not argv:
            raise ValueError("Select an official model/device/sequence recipe in launch_args")
        for name in ("data_path", "tokenizer_path"):
            if not Path(config[name]).exists():
                raise ValueError(f"Missing {name}")
        steps = config["train_steps"]
        if type(steps) is not int or steps <= 0:
            raise ValueError("train_steps must be positive")
        argv = [*argv, "--train-iters", str(steps), "--data-url", config["data_path"],
                "--tokenizer-model", config["tokenizer_path"], "--obs-save-path", config["output_root"]]
        required = {"train-iters": steps}
        if mode == "smoke":
            argv += ["--no-profile", "--remove-arguments", "profile,dynamic-profile,profile-with-stack"]
            required["profile"] = False
        else:
            ranks, world = config["profile_ranks"], config["world_size"]
            if not ranks or len(set(ranks)) != len(ranks) or any(type(r) is not int or not 0 <= r < world for r in ranks):
                raise ValueError("Invalid global profile ranks")
            start, end = config["profile_step_start"], config["profile_step_end"]
            if not 0 <= start < end or steps < end + 1:
                raise ValueError("Training must cover warmup: at least end+1 steps")
            if config.get("profile_with_stack") or config.get("dynamic_profile"):
                raise ValueError("Use static profile without stack")
            argv += ["--profile", "--profile-ranks", " ".join(map(str, ranks)),
                     "--profile-step-start", str(start), "--profile-step-end", str(end),
                     "--remove-arguments", "dynamic-profile,profile-with-stack"]
            required.update({"profile": True, "profile-ranks": ranks,
                             "profile-step-start": start, "profile-step-end": end})
            schedule = {"skip_first": start, "warmup": 1, "active": end-start, "repeat": 1}
            expected = ranks
    command = [config["python"], "launch.py", *argv]
    script = "set -euo pipefail\nsource " + shlex.quote(config["environment_entry"]) + "\ncd " + shlex.quote(str(source)) + "\nexec " + shlex.join(command) + "\n"
    return {"cwd": str(source), "argv": command, "bash_script": script,
            "mode": mode, "schedule": schedule, "expected_ranks": expected,
            "required_effective_args": required, "status": "PREVIEW",
            "required_checks": ["official merged start_args matches required_effective_args", "healthy idle authorized devices", "project output paths and environment"]}


def check_effective(config, actual):
    prepared = prepare(config)
    for key, expected in prepared["required_effective_args"].items():
        value = actual.get(key)
        if key == "profile":
            value = key in actual and actual[key] is not False and actual[key] is not None
        elif key == "profile-ranks" and isinstance(value, str):
            value = [int(x) for x in value.replace(",", " ").split()]
        elif isinstance(expected, int) and not isinstance(expected, bool):
            value = int(value) if value is not None else None
        if value != expected:
            raise ValueError(f"Official effective argument mismatch: {key}")
    if "dynamic-profile" in actual or "profile-with-stack" in actual:
        raise ValueError("Unexpected dynamic/stack profiling in effective arguments")
    return {"status": "EFFECTIVE_ARGS_MATCH", "mode": prepared["mode"]}


def union_duration(intervals):
    total, right = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0, end-max(start, right))
        right = max(right, end)
    return total


def verify(config, manifest, root):
    mode = config.get("mode", "profile")
    if mode == "environment":
        raise ValueError("Environment mode records help exit code and environment log, not training completion")
    if manifest.get("training_exit_code") != 0 or manifest.get("completed_steps", 0) < config["train_steps"]:
        raise ValueError("Training did not complete requested steps")
    inside(root, manifest["training_log"])
    if mode == "smoke":
        return {"status": "VERIFIED_TRAINING_MANIFEST", "completed_steps": manifest["completed_steps"],
                "note": "Review actual training log and official effective arguments; no profile required."}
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
    parser.add_argument("action", choices=["prepare", "verify", "check-effective"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--effective-args")
    parser.add_argument("--script-output", help="Write preview Bash script under configured output_root; does not execute it")
    parser.add_argument("--manifest")
    parser.add_argument("--run")
    args = parser.parse_args()
    try:
        config = read(args.config)
        if args.action == "prepare":
            value = prepare(config)
            if args.script_output:
                destination = Path(args.script_output).resolve()
                if not destination.is_relative_to(Path(config["output_root"]).resolve()):
                    raise ValueError("Script output must be inside output_root")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(value["bash_script"], encoding="utf-8")
        elif args.action == "check-effective":
            value = check_effective(config, read(args.effective_args))
        else:
            value = verify(config, read(args.manifest), Path(args.run).resolve())
        print(json.dumps(value, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
