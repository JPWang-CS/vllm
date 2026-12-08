"""Prepare the official PanGu launch.py command and verify real profile evidence.

This helper never implements training. Profile rank selection belongs to the
external training YAML (``profile.ranks: all``); the official launch.py remains
the only training entry point.
"""
import argparse, csv, json, re, shlex
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def inside(root, name):
    path=(root/name).resolve(); base=root.resolve()
    if not path.is_relative_to(base) or not path.is_file(): raise ValueError(f"Missing or outside run directory: {name}")
    return path


def norm_key(key): return str(key).strip().lstrip("-").replace("_", "-")


def canonical_args(actual): return {norm_key(k): v for k,v in actual.items()}


def yaml_has_all_ranks(path, source):
    path=Path(path).resolve(); source=Path(source).resolve()
    if not path.is_relative_to(source) or not path.name.endswith("_train.yaml"):
        raise ValueError("profile_yaml must be the official *_train.yaml under source_root; prepare does not use an unrelated copy")
    import yaml
    value=yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value,dict) or value.get("train_config",{}).get("profile",{}).get("ranks")!="all":
        raise ValueError("profile_yaml must explicitly set train_config.profile.ranks: all; prepare does not edit external YAML")


def expected_train_yaml(source, launch_args):
    values={}
    for i,arg in enumerate(launch_args):
        if arg in ("--model","--sequence-lens") and i+1<len(launch_args): values[arg]=launch_args[i+1]
    model=values.get("--model"); sequence=values.get("--sequence-lens")
    if not model or not sequence: raise ValueError("launch_args must declare --model and --sequence-lens for profile_yaml routing")
    if "/" in model:
        rel=Path("config")/model/(f"{Path(model).name}_seq_{sequence}_train.yaml")
    else:
        rel=Path("config")/"llm"/model/(f"model_{model}_seq_{sequence}_train.yaml")
    return (Path(source).resolve()/rel).resolve()


def as_remove_list(config):
    value=config.get("remove_arguments", [])
    if not isinstance(value, list) or not all(isinstance(x,str) for x in value): raise ValueError("remove_arguments must be a string list")
    return value


def merge_remove(config, required):
    out=[]
    for item in [*as_remove_list(config), *required]:
        for part in item.split(","):
            part=part.strip()
            if part and part not in out: out.append(part)
    return ",".join(out)


def prepare(config):
    source=Path(config["source_root"]).resolve()
    if not (source/"launch.py").is_file(): raise ValueError("source_root must contain the real launch.py")
    mode=config.get("mode","profile")
    if mode not in ("environment","smoke","profile"): raise ValueError("mode must be environment, smoke or profile")
    if not Path(config["environment_entry"]).is_file() or not Path(config["python"]).is_file(): raise ValueError("Select existing environment entry and Python")
    argv=config.get("launch_args",[])
    if not isinstance(argv,list) or not all(isinstance(x,str) for x in argv): raise ValueError("launch_args must be an explicit argument list")
    seen=set()
    for arg in argv:
        if arg.startswith("--"):
            key=arg.split("=",1)[0]; canonical="--"+key[5:] if key.startswith("--no-") else key
            if canonical in seen: raise ValueError(f"Duplicate or conflicting option: {key}")
            seen.add(canonical)
    managed={"--train-iters","--data-url","--tokenizer-model","--obs-save-path","--profile","--profile-ranks","--profile-step-start","--profile-step-end","--profile-with-stack","--dynamic-profile","--remove-arguments","--inference"}
    if mode!="environment" and seen&managed: raise ValueError(f"Use declared fields for managed options: {sorted(seen&managed)}")
    schedule=None; expected=[]; required={}
    if mode=="environment": argv=["--help"]
    else:
        if not argv: raise ValueError("Select an official model/device/sequence recipe in launch_args")
        for name in ("data_path","tokenizer_path"):
            if not Path(config[name]).exists(): raise ValueError(f"Missing {name}")
        steps=config["train_steps"]
        if type(steps) is not int or steps<=0: raise ValueError("train_steps must be positive")
        argv=[*argv,"--train-iters",str(steps),"--data-url",config["data_path"],"--tokenizer-model",config["tokenizer_path"],"--obs-save-path",config["output_root"]]
        required={"train-iters":steps}
        if mode=="smoke":
            argv += ["--no-profile","--remove-arguments",merge_remove(config,["profile","dynamic-profile","profile-with-stack"])]
            required["profile"]=False
        else:
            profile_yaml=config.get("profile_yaml")
            if not profile_yaml or not Path(profile_yaml).is_file(): raise ValueError("profile_yaml is required and must be an existing external training YAML")
            expected_yaml=expected_train_yaml(source,argv)
            if Path(profile_yaml).resolve()!=expected_yaml: raise ValueError(f"profile_yaml must match official recipe path: {expected_yaml}")
            yaml_has_all_ranks(profile_yaml,source)
            ranks=config["profile_ranks"]; world=config["world_size"]
            if not ranks or len(set(ranks))!=len(ranks) or any(type(r) is not int or not 0<=r<world for r in ranks): raise ValueError("Invalid global profile ranks")
            start,end=config["profile_step_start"],config["profile_step_end"]
            if not 0<=start<end or steps<end+1: raise ValueError("Training must cover configured profile end")
            if config.get("profile_with_stack") or config.get("dynamic_profile"): raise ValueError("Use static profile without stack")
            # Do not pass --profile-ranks: the external YAML owns the all-rank selection.
            argv += ["--profile","--profile-step-start",str(start),"--profile-step-end",str(end),"--remove-arguments",merge_remove(config,["dynamic-profile","profile-with-stack"])]
            required.update({"profile":True,"profile-step-start":start,"profile-step-end":end,"profile-ranks":list(ranks)})
            schedule={"skip_first":start,"wait":0,"warmup":1,"active":end-start,"repeat":1}; expected=ranks
    command=[config["python"],"launch.py",*argv]
    script="set -eo pipefail\nsource "+shlex.quote(config["environment_entry"])+"\nset -u\ncd "+shlex.quote(str(source))+"\nexec "+shlex.join(command)+"\n"
    return {"cwd":str(source),"argv":command,"bash_script":script,"mode":mode,"recipe":config.get("recipe","reduced_3b"),"recipe_contract":config.get("recipe_contract"),"schedule":schedule,"expected_ranks":expected,"required_effective_args":required,"status":"PREVIEW","required_checks":["official merged start_args matches effective requirements","profile YAML explicitly selects all ranks","healthy idle authorized devices","project output paths and environment"]}


def check_effective(config, actual):
    prepared=prepare(config); actual=canonical_args(actual)
    for key,expected in prepared["required_effective_args"].items():
        value=actual.get(norm_key(key))
        if key=="profile": value=key in actual and actual[key] is not False and actual[key] is not None
        elif key=="profile-ranks" and isinstance(value,str):
            value=value.replace(","," ").split()
            try: value=[int(x) for x in value]
            except ValueError: pass
        elif isinstance(expected,int) and not isinstance(expected,bool): value=int(value) if value is not None else None
        if value!=expected: raise ValueError(f"Official effective argument mismatch: {key}")
    contract=prepared.get("recipe_contract") or {}
    for key in ("num_layers","hidden_size","ffn_hidden_size","num_attention_heads","num_query_groups","kv_channels","tensor_model_parallel_size","global_batch_size"):
        expected=contract.get(key)
        if expected is not None and str(actual.get(key.replace("_","-")))!=str(expected):
            raise ValueError(f"Official recipe contract mismatch: {key}")
    if contract.get("use_fsdp2") is True and actual.get("use-fsdp2") is not True:
        raise ValueError("Official recipe contract mismatch: use_fsdp2")
    if contract.get("use_fsdp2") is False and actual.get("use-fsdp2") is True:
        raise ValueError("Official recipe contract mismatch: use_fsdp2")
    if contract.get("fix_release_input_after_recompute") is True and actual.get("fix-release-input-after-recompute") is not True:
        raise ValueError("Official recipe contract mismatch: fix_release_input_after_recompute")
    for key, expected in (contract.get("official_flags") or {}).items():
        if str(actual.get(key)) != str(expected):
            raise ValueError(f"Official recipe contract mismatch: {key}")
    if contract.get("engram_layer_ids") is None:
        if any(key in actual for key in ("engram-layer-ids","engram-vocab-size","engram-n-embed-per-ngram")):
            raise ValueError("full recipe must not enable Engram")
    else:
        for key in ("engram_layer_ids","engram_vocab_size","engram_n_embed_per_ngram"):
            expected=contract.get(key)
            if expected is not None and str(actual.get(key.replace("_","-")))!=str(expected):
                raise ValueError(f"Official recipe contract mismatch: {key}")
    for key in ("dynamic-profile","profile-with-stack"):
        if key in actual and actual[key] not in (False,None,"false","0",0): raise ValueError(f"Unexpected enabled profiling option: {key}")
    return {"status":"EFFECTIVE_ARGS_MATCH","mode":prepared["mode"]}


def decimal(value):
    try: return Decimal(str(value))
    except (InvalidOperation,TypeError): return None


def event_steps(events):
    out=set()
    for e in events:
        name=str(e.get("name","")); m=re.search(r"ProfilerStep[#:_-]?(\d+)",name,re.I)
        if m: out.add(int(m.group(1)))
    return out


def csv_steps(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    key=next((k for k in ("Step Id","StepID","Step") if k in (rows[0] if rows else {})),None)
    return {int(float(r[key])) for r in rows if key and r.get(key,"" ).strip().isdigit()}


def load_events(path):
    value=read(path); return value.get("traceEvents",[]) if isinstance(value,dict) else value if isinstance(value,list) else []


def classify(event):
    args=event.get("args",{}) or {}; name=str(event.get("name",args.get("Name",args.get("Type","")))); typ=str(args.get("Task Type",args.get("task_type",name))).upper(); cat=str(event.get("cat","")).lower()
    if "HCCLLAUNCHAICPUKERNEL" in name.upper() or "HCCL" in name.upper() and "LAUNCH" in name.upper(): return "launch"
    if "COMMUNICATION" in cat or "HCCL" in cat or typ=="COMMUNICATION": return "communication"
    if any(x in typ for x in ("AI_CORE","AI_VECTOR_CORE","MIX_AIC","MIX_AIV")) or cat in ("kernel","npu_kernel","aicore","aivector"): return "compute"
    return "other"


def expected_steps_from_schedule(schedule):
    if not schedule: return set()
    start=int(schedule.get("skip_first",0))+int(schedule.get("wait",0))+1
    active=int(schedule.get("active",0)); return set(range(start,start+active))


def log_iterations(path):
    text=path.read_text(encoding="utf-8",errors="replace")
    return {int(m.group(1)) for m in re.finditer(r"iteration\s+0*(\d+)\s*/\s*\d+",text,re.I)}


def verify(config,manifest,root):
    mode=config.get("mode","profile")
    if mode=="environment": raise ValueError("Environment mode records help, not training completion")
    if manifest.get("training_exit_code")!=0 or manifest.get("completed_steps",0)<config["train_steps"]: raise ValueError("Training did not complete requested steps")
    log_path=inside(root,manifest["training_log"])
    exit_name=manifest.get("training_exit")
    if not exit_name: raise ValueError("Manifest must name training_exit")
    exit_path=inside(root,exit_name)
    if exit_path.read_text(encoding="utf-8",errors="replace").strip()!="0": raise ValueError("Training exit file is not 0")
    iterations=log_iterations(log_path); expected_iterations=set(range(1,config["train_steps"]+1))
    if iterations!=expected_iterations: raise ValueError(f"Training log iteration coverage mismatch: {sorted(iterations)}")
    if mode=="smoke": return {"status":"VERIFIED_TRAINING_MANIFEST","completed_steps":manifest["completed_steps"]}
    records=manifest.get("ranks",[])
    if sorted(r.get("global_rank") for r in records)!=sorted(config["profile_ranks"]): raise ValueError("Missing or duplicated target ranks")
    schedule=manifest.get("metadata",{}).get("schedule",{})
    expected=expected_steps_from_schedule(schedule)
    result=[]
    for rank in records:
        for field in ("host","local_rank","device","trace","operator_csv","metadata"):
            if field not in rank: raise ValueError(f"Missing {field}")
        meta=read(inside(root,rank["metadata"])); actual_rank=meta.get("rank_id",meta.get("rank"));
        if actual_rank is None: raise ValueError("Profiler metadata is missing rank_id")
        if int(actual_rank)!=int(rank["global_rank"]): raise ValueError("Profiler metadata rank mismatch")
        events=load_events(inside(root,rank["trace"])); trace_ids=event_steps(events); csv_ids=csv_steps(inside(root,rank["operator_csv"]))
        actual=trace_ids & csv_ids if trace_ids and csv_ids else trace_ids or csv_ids
        if expected and actual!=expected: raise ValueError(f"Real profiler StepId mismatch: {sorted(actual)} != {sorted(expected)}")
        if not actual: raise ValueError("No real ProfilerStep or StepId in trace/CSV")
        compute=[]; communication=[]
        for e in events:
            ts,dur=decimal(e.get("ts")),decimal(e.get("dur"));
            if ts is None or dur is None or dur<=0: continue
            lane=classify(e); interval=(ts,ts+dur)
            if lane=="compute": compute.append(interval)
            elif lane=="communication": communication.append(interval)
        if not compute: raise ValueError("No positive-duration device compute events; inspect event args/cats")
        with inside(root,rank["operator_csv"]).open(encoding="utf-8-sig",newline="") as h:
            csv_reader=csv.DictReader(h); csv_rows=list(csv_reader)
            if not any(any(str(v).strip() for v in row.values()) for row in csv_rows): raise ValueError("Empty operator export")
            devices={str(row.get("Device_id",row.get("Device ID",""))).strip() for row in csv_rows if row.get("Device_id",row.get("Device ID","")) is not None}
            if str(rank["device"]) not in devices: raise ValueError("Manifest device does not match operator CSV Device_id")
        result.append({"global_rank":rank["global_rank"],"device":rank["device"],"step_ids":sorted(actual),"kernel_duration_sum_us":float(sum(b-a for a,b in compute)),"communication_duration_sum_us":float(sum(b-a for a,b in communication))})
    return {"status":"VERIFIED_PROFILE","ranks":result,"note":"Step/device bindings came from profiler metadata plus real trace/CSV; rank-local clocks are not calibrated."}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("action",choices=["prepare","verify","check-effective"]); parser.add_argument("--config",required=True); parser.add_argument("--effective-args"); parser.add_argument("--script-output"); parser.add_argument("--manifest"); parser.add_argument("--run"); args=parser.parse_args()
    try:
        config=read(args.config)
        if args.action=="prepare":
            value=prepare(config)
            if args.script_output:
                dest=Path(args.script_output).resolve()
                if not dest.is_relative_to(Path(config["output_root"]).resolve()): raise ValueError("Script output must be inside output_root")
                dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(value["bash_script"],encoding="utf-8")
        elif args.action=="check-effective": value=check_effective(config,read(args.effective_args))
        else: value=verify(config,read(args.manifest),Path(args.run).resolve())
        print(json.dumps(value,ensure_ascii=False,indent=2))
    except (ValueError,KeyError,TypeError,OSError) as exc: parser.exit(1,f"ERROR: {exc}\n")


if __name__=="__main__": main()
