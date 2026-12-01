"""Pangu P/D adapter extracted from the validated role/frontend workflow.

Runtime locations, network identities and evaluation inputs are supplied by the
caller. Role startup, frontend requests and external cleanup share this entry.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CASE_PREFIX = ""
MODEL = "pangu"
PORT_NAMES = ('producer','consumer','proxy','front','producer_kv','consumer_kv','log_mirror')
DEFAULT_PORTS = dict.fromkeys(PORT_NAMES)



def resolve_service_ports(payload):
    ports = dict(DEFAULT_PORTS)
    for source in (payload.get('service_ports', {}), payload.get('_fullnet_ports', {})):
        for name in DEFAULT_PORTS:
            if name in source:
                value = source[name]
                if type(value) is not int or not 0 < value < 65536:
                    raise ValueError('invalid configured port: ' + name)
                ports[name] = value
    return ports
LOG_MIRROR_CHUNK_BYTES = 8 * 1024 * 1024
LOG_MIRROR_MAX_WINDOW_BYTES = 512 * 1024 * 1024
STACK = VENV_PY = CANN_SET_ENV = CANN_PREFIX = NIC = WEIGHTS_REALDIR = ""
ADAPTER = "models/pangu-7b/adapters/serve.py"
RELAY = "models/pangu-92b/adapters/pd_relay_proxy.py"
RUNTIME = {}


def configure_runtime(payload):
    """Resolve explicit runtime data; never infer a private server or SDK."""
    global STACK, VENV_PY, CANN_SET_ENV, CANN_PREFIX, NIC, WEIGHTS_REALDIR, RUNTIME
    global DEFAULT_PORTS, FROZEN_DATASET_ROWS, FROZEN_DATASET_BYTES, MEASUREMENTS
    value = payload.get('runtime', {})
    if not isinstance(value, dict): raise ValueError('runtime must be a mapping')
    required = ('stack_root','python','cann_set_env','cann_prefix','network_interface')
    if payload.get('mode') != 'finalize':
        for key in required:
            if not isinstance(value.get(key), str) or not value[key]:
                raise ValueError('runtime.' + key + ' is required')
    RUNTIME = dict(value)
    STACK = value.get('stack_root', '')
    VENV_PY = value.get('python', sys.executable)
    CANN_SET_ENV = value.get('cann_set_env', '')
    CANN_PREFIX = value.get('cann_prefix', '')
    NIC = value.get('network_interface', '')
    WEIGHTS_REALDIR = payload.get('model_path', '')
    supplied = payload.get('service_ports', {})
    if payload.get('mode') != 'finalize' and set(supplied) != set(PORT_NAMES):
        raise ValueError('service_ports must supply every model listener')
    DEFAULT_PORTS = {key:supplied.get(key) for key in PORT_NAMES}
    if supplied and payload.get("mode") != "finalize":
        from fullnet.deployment_preparation import validate_pd_port_plan
        validate_pd_port_plan(supplied, payload.get('preflight_ports', {}))
    FROZEN_DATASET_ROWS = payload.get('expected_samples')
    FROZEN_DATASET_BYTES = payload.get('expected_dataset_bytes')
    MEASUREMENTS = copy.deepcopy(payload.get('measurements', {"pd_mode":"split", "deferred_stages":["profile","performance"]}))



def read_json(path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def write_json_once(path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")


def write_json(path, value) -> None:
    write_json_once(path, value)


def inside(path, root: Path, label: str) -> Path:
    value = Path(path).resolve()
    if not value.is_relative_to(root):
        raise ValueError(f"{label} must be inside the canonical project")
    return value


def parse_mapping(path) -> dict:
    """board(NPU ID) -> Chip Phy-ID rows from the job's device-mapping.txt."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    labels = ("NPU ID", "Slot ID", "Chip ID", "Chip Phy-ID", "Chip Name")
    index = next((i for i, line in enumerate(lines)
                  if all(label in line.expandtabs() for label in labels)), None)
    if index is None:
        raise ValueError(f"mapping header missing: {path}")
    header = lines[index].expandtabs()
    starts = [header.index(label) for label in labels]
    result = {}
    for raw in lines[index + 1:]:
        line = raw.expandtabs()
        fields = [(line[start:end] if end is not None else line[start:]).strip()
                  for start, end in zip(starts, starts[1:] + [None])]
        if not fields[0] or not fields[4] or "mcu" in fields[4].lower():
            continue
        try:
            board, slot, chip, phy = (int(fields[0]), int(fields[1]),
                                      int(fields[2]), int(fields[3]))
        except ValueError:
            continue
        result.setdefault(board, []).append({"board_id": board, "slot_id": slot,
                                             "chip_id": chip, "chip_phy_id": phy,
                                             "name": fields[4]})
    return result


def driver_board_gate(job: Path, board: int, physical: int, host=None) -> dict:
    """The broker lease/preflight contract for exactly this device."""
    fleet = json.loads(os.environ.get("FULLNET_FLEET_DEVICES", ""))
    if fleet != [board]:
        raise ValueError(f"broker devices {fleet!r} do not equal selected board {[board]!r}")
    mapping = parse_mapping(job / "device-mapping.txt")
    selected = next((row for row in mapping.get(board, [])
                     if row["chip_phy_id"] == physical), None)
    if selected is None:
        raise ValueError(f"board {board} has no Chip Phy-ID {physical}: {mapping}")
    pre = job / f"device-{board}-pre.txt"
    if not pre.is_file() or not pre.read_text(encoding="utf-8", errors="replace").strip():
        raise ValueError(f"fresh broker preflight is missing or empty: {pre}")
    return {"fleet_devices": fleet, "host": host, "board_id": board,
            "physical_id": physical, "driver_row": selected,
            "mapping_path": str(job / "device-mapping.txt"),
            "preflight": str(pre), "health_source": "broker preflight"}


ACL_CHECK_CODE = (
    "import ctypes,json,os,sys; logic=int(sys.argv[1]); physical=int(sys.argv[2]); "
    "out=ctypes.c_int(-1); lib=ctypes.CDLL('libascendcl.so'); "
    "api=getattr(lib,'aclrtGetPhyDevIdByLogicDevId',None); "
    "fallback=getattr(lib,'aclrtGetUserDevIdByPhyDevId',None); "
    "api and setattr(api,'argtypes',[ctypes.c_int,ctypes.POINTER(ctypes.c_int)]); "
    "fallback and setattr(fallback,'argtypes',[ctypes.c_int,ctypes.POINTER(ctypes.c_int)]); "
    "chosen='aclrtGetPhyDevIdByLogicDevId' if api else 'aclrtGetUserDevIdByPhyDevId'; "
    "os.environ.pop('ASCEND_RT_VISIBLE_DEVICES',None) if not api else None; "
    "rc=(api(logic,ctypes.byref(out)) if api else fallback(physical,ctypes.byref(out))); "
    "print(json.dumps({'api':chosen,'runtime_device':logic if api else out.value,"
    "'physical_id':out.value if api else physical,'rc':rc})); "
    "raise SystemExit(0 if rc==0 else 1)")


def acl_runtime_check(project: Path, env: dict, runtime: int, physical: int) -> dict:
    """In-job official ACL re-verification of the physical<->runtime identity."""
    probe_env = dict(env)
    probe_env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    probe_env.pop("ASCEND_VISIBLE_DEVICES", None)
    completed = subprocess.run(
        source_exec(CANN_SET_ENV, [VENV_PY, "-B", "-c", ACL_CHECK_CODE,
                                   str(runtime), str(physical)]),
        cwd=project, env=probe_env, capture_output=True, text=True, timeout=180)
    payload = None
    for line in reversed(completed.stdout.splitlines()):
        try:
            payload = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    if completed.returncode or not isinstance(payload, dict) or payload.get("rc") != 0:
        raise RuntimeError("ACL runtime mapping check failed: " +
                           (completed.stderr or completed.stdout)[-1200:])
    got_runtime = payload.get("runtime_device") if payload.get("api") == "aclrtGetUserDevIdByPhyDevId" else runtime
    got_physical = payload.get("physical_id") if payload.get("api") == "aclrtGetPhyDevIdByLogicDevId" else physical
    if int(got_runtime) != int(runtime) or int(got_physical) != int(physical):
        raise RuntimeError(f"ACL mapping mismatch: {payload} vs runtime={runtime} physical={physical}")
    return {"status": "acl_runtime_mapping_verified", "probe": payload,
            "runtime_device": int(runtime), "physical_id": int(physical)}


def source_exec(set_env: str, argv: list) -> list:
    if not set_env:
        raise ValueError("selected CANN set_env.sh must be explicit for execution")
    command = ("set -e; source " + shlex.quote(set_env) + "; "
               "if [ \"${ASCEND_CUSTOM_OPP_PATH+x}\" = x ] && [ -z \"$ASCEND_CUSTOM_OPP_PATH\" ]; "
               "then unset ASCEND_CUSTOM_OPP_PATH; fi; exec " + shlex.join([str(a) for a in argv]))
    return ["bash", "--noprofile", "--norc", "-c", command]


def hixl_enabled(payload: dict) -> bool:
    """Keep the local HIXL path limited to the known A5 Pangu case."""
    return (payload.get("platform", "a5") == "a5"
            and payload.get("model", "pangu-7b") == "pangu-7b"
            and payload.get("hixl_local_comm_res_enable", True) is not False)


def hixl_endpoint_path(payload: dict, project: Path, job: Path) -> Path:
    value = payload.get("hixl_endpoint_dir") or str(job / "generated" / "hixlep")
    path = inside(Path(value), project / "runs", "HIXL endpoint directory")
    payload["hixl_endpoint_dir"] = str(path)
    return path


def hixl_environment(payload: dict, project: Path, job: Path) -> dict:
    if not hixl_enabled(payload):
        return {}
    return {"HIXL_LOCAL_COMM_RES_ENABLE": "1",
            "HIXLP_ENDPOINT_PATH": str(hixl_endpoint_path(payload, project, job))}


def run_hixl_resources(payload: dict, project: Path, job: Path,
                       env: dict, physical: int) -> dict | None:
    """Generate the local endpoint after ACL/device gates and before model Popen."""
    if not hixl_enabled(payload):
        return None
    endpoint_dir = hixl_endpoint_path(payload, project, job)
    command = source_exec(CANN_SET_ENV, [
        VENV_PY, "-B", "-m", "fullnet.hixl_resources",
        "--project", str(project), "--cann", CANN_PREFIX,
        "--output", str(endpoint_dir), "--physical-device", str(physical),
    ])
    completed = subprocess.run(command, cwd=project, env=env,
                               capture_output=True, text=True, timeout=600)
    log = job / "hixl-resources.log"
    log.write_text((completed.stdout or "") + "\n" + (completed.stderr or ""),
                   encoding="utf-8")
    if completed.returncode:
        raise RuntimeError("HIXL resource generation failed: "
                           + ((completed.stderr or completed.stdout or "")[-3500:]))
    receipt = None
    for line in reversed((completed.stdout or "").splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            receipt = candidate
            break
    if not isinstance(receipt, dict) or receipt.get("status") != "generated":
        raise RuntimeError("HIXL resource generator returned no generated receipt")
    write_json(job / "hixl-resources.json", receipt)
    return receipt


def run_datadist_probe(payload: dict, project: Path, job: Path,
                       env: dict, role: str, physical: int,
                       http_port: int, kv_port: int) -> dict:
    probe_ports = payload.get('preflight_ports')
    if probe_ports:
        from fullnet.deployment_preparation import validate_pd_port_plan
        validate_pd_port_plan(resolve_service_ports(payload), probe_ports)
        http_port, kv_port = probe_ports['http'], probe_ports[role + '_kv']
    endpoint_dir = hixl_endpoint_path(payload, project, job)
    endpoint = endpoint_dir / f"ub_endpoint_npu_{physical}.json"
    output = job / "communication-preflight.json"
    command = source_exec(CANN_SET_ENV, [
        VENV_PY, "-B", "-m", "fullnet.datadist_probe",
        "--project", str(project), "--role", role,
        "--host", str(payload["host"]), "--peer-host", str(payload["peer_host"]),
        "--http-port", str(http_port), "--kv-port", str(kv_port),
        "--endpoint", str(endpoint), "--output", str(output),
        "--case-id", str(payload["case_id"]), "--timeout", "600",
    ])
    completed = subprocess.run(command, cwd=project, env=env,
                               capture_output=True, text=True, timeout=660)
    (job / "communication-preflight.log").write_text(
        (completed.stdout or "") + "\n" + (completed.stderr or ""),
        encoding="utf-8")
    if not output.is_file():
        raise RuntimeError("communication preflight produced no receipt")
    receipt = read_json(output)
    if completed.returncode or receipt.get("status") != "passed" \
            or receipt.get("ports_released") is not True:
        raise RuntimeError("communication preflight failed: " + str(receipt))
    return receipt


def prepare_pd_observer(env: dict, project: Path, job: Path) -> dict:
    from fullnet.pd_observer import prepare_observer_environment
    return prepare_observer_environment(env, project, job)


def verify_pd_observer_hook(env: dict, project: Path, job: Path) -> dict:
    """Run private sitecustomize without importing vLLM or torch."""
    completed = subprocess.run(
        source_exec(CANN_SET_ENV, [VENV_PY, "-B", "-c", "pass"]),
        cwd=project, env=env, capture_output=True, text=True, timeout=180)
    (job / "pd-observer-hook-probe.log").write_text(
        (completed.stdout or "") + "\n" + (completed.stderr or ""), encoding="utf-8")
    receipt_path = Path(env["FULLNET_PD_OBSERVER_RECEIPT"])
    if completed.returncode or not receipt_path.is_file():
        raise RuntimeError("PD observer hook probe failed: "
                           + ((completed.stderr or completed.stdout or "")[-1800:]))
    receipt = read_json(receipt_path)
    if receipt.get("status") != "installed":
        raise RuntimeError("PD observer hook receipt is not installed: " + str(receipt))
    return receipt


def common_job_environment(base: dict, project: Path, job: Path, peer_hosts=()):
    env = os.environ.copy()
    env.update(base or {})
    ipc_root = inside(project / ".i", project, "IPC root")
    ipc_root.mkdir(parents=True, exist_ok=True)
    if len(os.fsencode(str(ipc_root))) + 9 + 37 >= 107:
        raise ValueError("project .i path leaves insufficient AF_UNIX socket budget")
    ipc = Path(tempfile.mkdtemp(prefix="", dir=ipc_root))
    for key, name in (("HOME", "home"), ("XDG_CACHE_HOME", "cache"),
                      ("PIP_CACHE_DIR", "cache/pip"),
                      ("TORCH_EXTENSIONS_DIR", "cache/torch-extensions"),
                      ("TRITON_CACHE_DIR", "cache/triton"),
                      ("VLLM_CACHE_ROOT", "cache/vllm"),
                      ("ASCEND_CACHE_PATH", "cache/ascend"),
                      ("ASCEND_WORK_PATH", "tmp/ascend"),
                      ("ASCEND_PROCESS_LOG_PATH", "logs/ascend")):
        path = job / name
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    for key in ("TMP", "TEMP", "TMPDIR"):
        env[key] = str(ipc)
    no_proxy = []
    for key in ("NO_PROXY", "no_proxy"):
        no_proxy.extend(item.strip() for item in env.get(key, "").split(",") if item.strip())
    for item in ("127.0.0.1", "localhost", *(peer_hosts or ())):
        if item and item not in no_proxy:
            no_proxy.append(item)
    merged = ",".join(dict.fromkeys(no_proxy))
    env["NO_PROXY"] = merged
    env["no_proxy"] = merged
    env["PYTHONUNBUFFERED"] = "1"
    return env, ipc


def cleanup_ipc(ipc):
    if ipc is None:
        return {"status": "none"}
    try:
        ipc.rmdir()
        return {"status": "removed", "path": str(ipc)}
    except OSError as exc:
        return {"status": "preserved_nonempty", "path": str(ipc),
                "error": f"{type(exc).__name__}: {exc}"}


def terminate_process(process):
    if process is None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait(timeout=5)
            return
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                process.wait(timeout=5)
                return
            time.sleep(.1)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def role_env(stack: str, role: str, host: str, runtime_device: int) -> dict:
    devices = str(runtime_device)
    roots = RUNTIME.get("python_paths") or [STACK + "/source/image/opt/vllm",
             STACK + "/source/image/workspace/omniinfer/components/omni-npu/src",
             STACK + "/source/image/workspace/omniinfer/components/omni-models",
             STACK + "/source/image/workspace/omniinfer/components/omni-cache",
             STACK + "/source/image/workspace/omniinfer/components/omni-eplb",
             STACK + "/source/image/workspace/omniinfer",
             CANN_PREFIX + "/python/site-packages"]
    return {
        "ASCEND_RT_VISIBLE_DEVICES": devices,
        "ASCEND_VISIBLE_DEVICES": devices,
        "HCCL_IF_IP": host,
        "GLOO_SOCKET_IFNAME": NIC,
        "ASCEND_TOOLKIT_HOME": CANN_PREFIX,
        "ASCEND_HOME_PATH": CANN_PREFIX,
        "ASCEND_OPP_PATH": CANN_PREFIX + "/opp",
        "PYTHONPATH": os.pathsep.join(roots),
        "LD_LIBRARY_PATH": os.pathsep.join(RUNTIME.get("library_paths") or [
            STACK + "/envs/pangu7b-native",
            "/usr/local/Ascend/driver/lib64/common",
            "/usr/local/Ascend/driver/lib64/driver",
            CANN_PREFIX + "/lib64",
            CANN_PREFIX + "/lib64/plugin/opskernel",
            CANN_PREFIX + "/lib64/plugin/nnengine",
            CANN_PREFIX + "/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64",
            "/usr/local/Ascend/driver/lib64"]),
        "VLLM_PLUGINS": "omni-npu,omni_custom_models,omni_npu_patches",
    }


def role_argv(project: Path, role: str, host: str, model_path: str, port: int,
              kv_port: int) -> list:
    kv_role = "kv_producer" if role == "producer" else "kv_consumer"
    return [VENV_PY, "-B", str(project / ADAPTER),
            "--model", model_path,
            "--served-model-name", MODEL,
            "--trust-remote-code",
            "--host", host,
            "--port", str(port),
            "--dtype", "bfloat16",
            "--max-model-len", "16384",
            "--tensor-parallel-size", "1",
            "--data-parallel-size", "1",
            "--pipeline-parallel-size", "1",
            "--distributed-executor-backend", "mp",
            "--max-num-batched-tokens", "512",
            "--max-num-seqs", "4",
            "--gpu-memory-utilization", "0.7",
            "--block-size", "128",
            "--kv-cache-dtype", "auto",
            "--load-format", "safetensors",
            "--enable-chunked-prefill",
            "--no-disable-hybrid-kv-cache-manager",
            "--seed", "0",
            "--kv-transfer-config", json.dumps({
                "kv_connector": "LLMDataDistConnector", "kv_role": kv_role,
                "kv_port": kv_port}),
            "--enforce-eager"]


def wait_http_ready(url: str, deadline_seconds: int, log_path: Path, process) -> dict:
    """Poll the role's own HTTP endpoint until the server really answers."""
    started = time.time()
    last_error = ""
    from fullnet.readiness import StartupLogGuard
    startup_log = StartupLogGuard(log_path)
    while time.time() - started < deadline_seconds:
        startup_log.check()
        if process is not None and process.poll() is not None:
            raise RuntimeError("service exited before readiness: see " + str(log_path))
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
                if response.status == 200:
                    payload = json.loads(response.read(1024 * 1024 + 1))
                    return {"ready": True, "elapsed": round(time.time() - started, 1),
                            "endpoint": url}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(5)
    raise RuntimeError(f"service not ready in {deadline_seconds}s: {last_error}; see {log_path}")


WEIGHTS_RE = re.compile(r"(?:\bweights?\s+(?:were\s+)?loaded\b|\bloaded\s+weights?\b|"
                        r"\bloading\s+weights?\s+took\b|\bmodel\s+loading\s+took\b)", re.I)
RANK_RE = re.compile(r"(?:\brank\s+(\d+)\s+in\s+world\s+size\s+(\d+)\b|"
                     r"\bworld_size\s*=\s*(\d+)\s+rank\s*=\s*(\d+)\b)", re.I)


def load_facts(log_path) -> dict:
    """Real loading evidence from this role's engine log."""
    facts = {"weights_loaded": False, "load_lines": [], "rank_world": []}
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return facts
    for line in text.splitlines():
        if WEIGHTS_RE.search(line) and len(facts["load_lines"]) < 12:
            facts["load_lines"].append(line.strip()[:600])
    for match in RANK_RE.finditer(text):
        rank = int(match.group(1) or match.group(4))
        world = int(match.group(2) or match.group(3))
        if [rank, world] not in facts["rank_world"]:
            facts["rank_world"].append([rank, world])
    facts["rank_world"] = facts["rank_world"][:8]
    facts["weights_loaded"] = bool(facts["load_lines"])
    return facts


def start_log_mirror(log_path, port: int) -> ThreadingHTTPServer:
    """Read-only full-window log service for the strict cross-host KV gate."""

    class MirrorHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            try:
                parsed = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/info":
                    info = Path(log_path).stat()
                    payload = {"identity": [info.st_dev, info.st_ino], "size": info.st_size}
                elif parsed.path == "/window":
                    start = int(query["start"][0])
                    end_values = query.get("end")
                    end = int(end_values[0]) if end_values else None
                    with Path(log_path).open("rb") as stream:
                        info = os.fstat(stream.fileno())
                        size = info.st_size
                        if end is None:
                            end = size
                        if not (0 <= start <= end <= size):
                            raise ValueError(f"invalid range {start}..{end} for size {size}")
                        if end - start > LOG_MIRROR_MAX_WINDOW_BYTES:
                            raise ValueError("window exceeds transfer bound")
                        stream.seek(start)
                        digest = hashlib.sha256()
                        chunks = []
                        remaining = end - start
                        while remaining:
                            chunk = stream.read(min(LOG_MIRROR_CHUNK_BYTES, remaining))
                            if not chunk:
                                raise ValueError("short read inside recorded range")
                            digest.update(chunk)
                            chunks.append(chunk)
                            remaining -= len(chunk)
                        payload = {"identity": [info.st_dev, info.st_ino],
                                   "offset_start": start, "offset_end": end,
                                   "size": size, "sha256": digest.hexdigest(),
                                   "bytes_b64": base64.b64encode(
                                       b"".join(chunks)).decode("ascii")}
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                body = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", port), MirrorHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class RoleRunner:
    """One real A5 P/D role service on its leased device."""

    last_instance = None

    def __init__(self, payload: dict, project: Path, job: Path,
                 child_created: dict | None = None):
        self.payload = payload
        self.project = project
        self.job = job
        self.child_created = child_created if child_created is not None else {"value": False}
        self.role = payload["mode"]
        self.host = payload["host"]
        self.peer = payload["peer_host"]
        self.board = int(payload["board_id"])
        self.physical = int(payload["physical_id"])
        self.runtime = int(payload["runtime_device"])
        self.weights = payload.get("weights") or str(project / "assets/weights/pangu-7b")
        self.model_path = payload.get("model_path") or WEIGHTS_REALDIR
        if not os.path.isdir(self.model_path):
            # Fall back to the registered symlink path (same files, read-only).
            self.model_path = self.weights
        self.ports = resolve_service_ports(payload)
        self.child = None
        self.mirror_server = None
        RoleRunner.last_instance = self

    def identity(self) -> dict:
        job_name = Path(os.environ.get("FULLNET_FLEET_JOB_ROOT", str(self.job))).name
        return {"case_id": CASE_PREFIX, "model": "pangu-7b", "role": self.role,
                "host": self.host, "job": job_name,
                "request_id": self.payload.get("request_id", ""),
                "expected_ranks": [0], "expected_world": 1}

    def check_job_identity(self) -> dict:
        """Bind this job to the current fleet config + task selection."""
        identity = self.identity()
        if not identity["request_id"]:
            raise ValueError("role payload has no bound request_id")
        config_path = self.job / "config.json"
        if not config_path.is_file():
            raise ValueError(f"fleet config.json is missing: {config_path}")
        config = read_json(config_path)
        if config.get("project") != str(self.project) or config.get("job") != identity["job"]:
            raise ValueError("fleet config project/job identity differs")
        if config.get("devices") != [self.board]:
            raise ValueError(f"fleet config devices {config.get('devices')} differ from board {[self.board]}")
        spec_path = self.job / "role-spec.json"
        if spec_path.is_file():
            spec = read_json(spec_path)
            for key in ("case_id", "role", "host", "request_id", "job"):
                if key in spec and spec[key] != identity[key]:
                    raise ValueError(f"role-spec identity differs: {key}={spec.get(key)!r}")
        return {"fleet_config": config, "identity": identity}

    def run(self) -> int:
        binding = self.check_job_identity()
        identity = binding["identity"]
        gate = driver_board_gate(self.job, self.board, self.physical, self.host)
        mapping = acl_runtime_check(self.project, os.environ.copy(),
                                    self.runtime, self.physical)
        if self.board != self.physical or self.board != self.runtime:
            mapping["non_identity_mapping"] = {"board_id": self.board,
                                               "physical_id": self.physical,
                                               "runtime_device": self.runtime}
        port = self.ports["producer"] if self.role == "producer" else self.ports["consumer"]
        kv_port = self.ports["producer_kv"] if self.role == "producer" else self.ports["consumer_kv"]
        env, ipc = common_job_environment(
            role_env(STACK, self.role, self.host, self.runtime),
            self.project, self.job, peer_hosts=(self.host, self.peer))
        env['PYTHONPATH'] = str(self.project/'src') + os.pathsep + env.get('PYTHONPATH','')
        env = prepare_pd_observer(env, self.project, self.job)
        observer_receipt = verify_pd_observer_hook(env, self.project, self.job)
        env.update(hixl_environment(self.payload, self.project, self.job))
        hixl_receipt = run_hixl_resources(
            self.payload, self.project, self.job, env, self.physical)
        communication_receipt = run_datadist_probe(
            self.payload, self.project, self.job, env, self.role,
            self.physical, self.ports["producer"], kv_port)
        preparation = None
        if self.role == 'producer':
            prepared = subprocess.run(source_exec(CANN_SET_ENV, [VENV_PY, '-B',
                str(Path(__file__).resolve()), '--mode', 'pre-model-prepare',
                '--payload', json.dumps(self.payload)]), cwd=self.project, env=env,
                capture_output=True, text=True,
                timeout=max(600, int(self.payload.get('_fullnet_device_wait_seconds', 600)) + 120))
            (self.job/'pre-model-prepare.log').write_text(prepared.stdout+'\n'+prepared.stderr,encoding='utf-8')
            if prepared.returncode:
                raise RuntimeError('pre-model preparation failed: '+(prepared.stdout+prepared.stderr)[-3500:])
            preparation = read_json(self.job/'pre-model-preparation.json')
        logs = self.job / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"pd-split-{self.role}.log"
        command = source_exec(CANN_SET_ENV, role_argv(
            self.project, self.role, self.host, self.model_path, port, kv_port))
        previous = None
        started_at = time.time()
        code = None
        try:
            if os.name == "posix":
                previous = signal.signal(signal.SIGTERM, self.on_term)
            with log_path.open("w", encoding="utf-8") as output:
                self.child = subprocess.Popen(command, cwd=self.project, env=env,
                                              stdout=output, stderr=subprocess.STDOUT,
                                              start_new_session=True)
                self.child_created["value"] = True
                service = {"pid": self.child.pid, "pgid": self.child.pid,
                           "argv": command, "role": self.role, "host": self.host,
                           "device": {"board_id": self.board,
                                      "physical_id": self.physical,
                                      "runtime_device": self.runtime},
                           "log": str(log_path), "started_at": started_at,
                           "endpoint": f"http://{self.host}:{port}",
                           "identity": identity}
                write_json(self.job / "service-process.json", service)
                if preparation:
                    bind = subprocess.run(source_exec(CANN_SET_ENV, [VENV_PY, '-B',
                        str(Path(__file__).resolve()), '--mode','pre-model-bind','--payload',
                        json.dumps({**self.payload,'experiment':preparation['experiment'],
                                    'model_pid':self.child.pid,'model_argv':role_argv(
                                        self.project,self.role,self.host,self.model_path,port,kv_port)})]),
                        cwd=self.project,env=env,capture_output=True,text=True,timeout=60)
                    if bind.returncode:
                        raise RuntimeError('model owner binding failed: '+(bind.stdout+bind.stderr)[-2500:])
                self.mirror_server = start_log_mirror(log_path, self.ports["log_mirror"])
                # The service binds the NIC address (--host), so readiness must
                # poll the same endpoint; loopback is not bound on these hosts.
                ready = wait_http_ready(f"http://{self.host}:{port}", 3600, log_path, self.child)
                facts = load_facts(log_path)
                record = {"status": "ROLE_READY", "role": self.role, "host": self.host,
                          "peer": self.peer, "pid": self.child.pid,
                          "endpoint": service["endpoint"],
                          "kv_endpoint": f"{self.host}:{kv_port}",
                          "broker_gate": gate, "mapping": mapping, "ready": ready,
                          "load_facts": facts, "model_started": True,
                          "job_identity": identity, "tmpdir": env.get("TMPDIR"),
                          "pd_observer_hook": observer_receipt,
                          "communication_preflight": communication_receipt}
                if hixl_receipt:
                    record["hixl_resources"] = hixl_receipt
                write_json(self.job / "role-ready.json", record)
                validation = {"stage": "role_ready", "schema": "tp.runtime-progress.v1",
                              "case_id": identity["case_id"], "model": "pangu-7b",
                              "role": self.role, "host": self.host,
                              "job": identity["job"],
                              "request_id": identity["request_id"],
                              "expected_ranks": [0], "expected_world": 1,
                              "model_started": True, "pid": self.child.pid,
                              "load_facts": facts, "broker_gate": gate,
                              "mapping": mapping, "observed_at": time.time(),
                              "pd_observer_hook": observer_receipt,
                              "communication_preflight": communication_receipt}
                if preparation:
                    validation.update(experiment=preparation['experiment'],
                        preflight_receipt=str(Path(preparation['experiment'])/'validation/pre-model-owner.json'))
                if hixl_receipt:
                    validation["hixl_resources"] = hixl_receipt
                validation["communication_preflight"] = communication_receipt
                write_json(self.job / "validation.json", validation)
                code = self.child.wait()
        except BaseException:
            terminate_process(self.child)
            raise
        finally:
            if self.mirror_server is not None:
                self.mirror_server.shutdown()
                self.mirror_server.server_close()
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
            ipc_status = cleanup_ipc(ipc)
        result = {"status": "role_exited", "role": self.role, "exit": code,
                  "host": self.host, "broker_gate": gate, "mapping": mapping,
                  "model_started": self.child_created["value"],
                  "pid": self.child.pid if self.child is not None else None,
                  "log": str(log_path),
                  "log_mirror_port": self.ports["log_mirror"],
                  "ipc_cleanup": ipc_status, "identity": identity}
        write_json_once(self.job / "result.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return code

    def on_term(self, signum, _frame):
        terminate_process(self.child)
        raise KeyboardInterrupt("role received TERM")


def run_prepare(payload: dict, project: Path, job: Path) -> int:
    """Keep a5_pd_role.py's CPU contract: reviewable plan, no model start."""
    role = payload.get("role", "producer")
    hosts = {"producer": payload["producer_host"],
             "consumer": payload["consumer_host"]}
    host = payload.get("host") or hosts[role]
    plan = {
        "schema_version": 1, "status": "reviewable", "case": CASE_PREFIX,
        "model": "pangu-7b", "platform": "a5", "ports": resolve_service_ports(payload),
        "hosts": hosts,
        "runtime": {"selected_python": VENV_PY, "cann_set_env": CANN_SET_ENV},
        "assets": {"weights": payload.get("weights") or str(project / "assets/weights/pangu-7b"),
                   "model_path": WEIGHTS_REALDIR, "read_only": True},
        "network": {"interface": NIC},
        "no_model_started": True,
    }
    write_json(job / "plan.json", plan)
    result = {"status": "CPU_PREPARED", "role": role, "host": host,
              "plan": str(job / "plan.json"), "no_model_started": True,
              "business_acceptance": "NOT_VALIDATED"}
    write_json(job / "result.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def forward(url: str, method: str, body: bytes = b"", headers=None):
    request = urllib.request.Request(url, data=body if method == "POST" else None,
                                     method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return (response.status, response.read(),
                    response.headers.get("Content-Type", "application/json"))
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "application/json")
    except Exception as exc:
        return 502, json.dumps({"error": str(exc)}).encode(), "application/json"


def make_front_handler(producer: str, consumer: str, relay: str, model: str):
    class FrontHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            if self.path == "/metrics_snapshot":
                results = {}
                for role, target in (("producer", producer), ("consumer", consumer)):
                    status, body, _ = forward(target + "/metrics", "GET")
                    results[role] = (body.decode(errors="replace") if status == 200
                                     else "error:" + body.decode(errors="replace"))
                payload = json.dumps(results).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            status, body, content = forward(relay + self.path, "GET")
            self.send_response(status)
            self.send_header("Content-Type", content)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
            status, payload, content = forward(relay + self.path, "POST", body, headers)
            self.send_response(status)
            self.send_header("Content-Type", content)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return FrontHandler


def run_front_child(payload: dict, project: Path, job: Path) -> int:
    """Relay + facade child, started by fullnet run_experiment (single owner)."""
    ports = resolve_service_ports(payload)
    hosts = {"producer": payload["producer_host"],
             "consumer": payload["consumer_host"]}
    relay_process = None
    server = None
    try:
        relay_process = subprocess.Popen(
            [VENV_PY, "-B", str(project / RELAY), "--model", MODEL,
             "--prefill", f"{hosts['producer']}:{ports['producer']}",
             "--decode", f"{hosts['consumer']}:{ports['consumer']}",
             "--bind-address", "0.0.0.0", "--port", str(ports["proxy"])],
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        server = ThreadingHTTPServer(("127.0.0.1", ports["front"]),
                                     make_front_handler(
                                         f"http://{hosts['producer']}:{ports['producer']}",
                                         f"http://{hosts['consumer']}:{ports['consumer']}",
                                         f"http://127.0.0.1:{ports['proxy']}", MODEL))
        write_json(job / "front-ready.json",
                   {"status": "facade_started", "relay_pid": relay_process.pid,
                    "front_port": ports["front"],
                    "producer": hosts["producer"], "consumer": hosts["consumer"],
                    "at": time.time()})
        server.serve_forever()
    finally:
        if server is not None:
            server.server_close()
        if relay_process is not None and relay_process.poll() is None:
            relay_process.terminate()
            try:
                relay_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                relay_process.kill()
                relay_process.wait()
    return 0


# ---------------------------------------------------------------------------
# Frozen evaluation inputs and generation settings are supplied by the caller.
# Preserve the original seed,
# temperature 0, top_p 1, no truncation (denominator stays 48).  The frozen
# contract is evaluation.original.json; only dataset/official_metrics are
# re-pointed to the current job's frozen_inputs paths.
# ---------------------------------------------------------------------------
FROZEN_DATASET_ROWS = None
FROZEN_DATASET_BYTES = None
MEASUREMENTS = {}


def build_front_config(payload: dict, project: Path, job: Path,
                       producer: str, consumer: str, model_path: str) -> dict:
    """Frozen experiment config from evaluation.original.json (proven contract).

    The original evaluation contract (scope/metric/context_limit/
    add_special_tokens/minimum_score/budgets) is copied verbatim; only
    dataset and official_metrics are replaced with the current job's
    frozen_inputs paths supplied by payload.frozen_inputs.
    """
    ports = resolve_service_ports(payload)
    frozen = payload.get("frozen_inputs") or {}
    dataset_value = frozen.get("dataset")
    constants_value = frozen.get("constants")
    contract_value = frozen.get("evaluation_contract")
    if not (dataset_value and constants_value and contract_value):
        raise ValueError("payload.frozen_inputs must supply dataset, constants "
                         "and evaluation_contract paths from the staged CPU "
                         "input job")
    dataset = Path(dataset_value)
    constants = Path(constants_value)
    contract_path = Path(contract_value)
    for path in (dataset, constants, contract_path):
        if not path.is_file():
            raise FileNotFoundError(f"frozen input is missing: {path}")
    lines = [line for line in dataset.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if type(FROZEN_DATASET_ROWS) is not int or FROZEN_DATASET_ROWS < 1:
        raise ValueError("expected_samples must be declared before freezing evaluation")
    if len(lines) != FROZEN_DATASET_ROWS:
        raise ValueError(f"frozen dataset must contain exactly {FROZEN_DATASET_ROWS} "
                         f"samples: {len(lines)}")
    if FROZEN_DATASET_BYTES is not None and dataset.stat().st_size != FROZEN_DATASET_BYTES:
        raise ValueError(f"frozen dataset byte size differs: {dataset.stat().st_size} "
                         f"!= {FROZEN_DATASET_BYTES}")
    original = read_json(contract_path)
    contract = original.get("evaluation", original)
    if not isinstance(contract, dict) or not isinstance(contract.get("dataset"), str):
        raise ValueError(f"evaluation contract has no evaluation.dataset: {contract_path}")
    redirected = copy.deepcopy(contract)
    redirected["dataset"] = str(dataset)
    redirected["official_metrics"] = str(constants)
    evaluation = dict(redirected)
    frozen_env = role_env(STACK, "producer", producer,
                          int(payload.get("producer_runtime", 0)))
    frozen_env = prepare_pd_observer(frozen_env, project, job)
    frozen_env.update(hixl_environment(payload, project, job))
    return {
        "schema_version": 1, "model": "pangu-7b", "platform": "a5",
        "devices": [int(payload.get("producer_runtime", 0))],
        "changes": [], "resolved_changes": [],
        "identity": {"architecture": "PanguEmbeddedForCausalLM", "weights": model_path,
                     "dtype": "bfloat16", "quantization": "none", "tp": 1, "dp": 1, "pp": 1,
                     "pd_mode": "split", "kv_cache_dtype": "auto", "max_model_len": 16384,
                     "max_batched_tokens": 512, "max_seqs": 4, "expert_parallel": False},
        "env": frozen_env,
        "service": {"argv": [VENV_PY, "-B", str(Path(__file__).resolve()),
                             "--mode", "front-child", "--job-root", str(job),
                             "--payload", json.dumps(payload)],
                    "base_url": f"http://127.0.0.1:{ports['front']}/v1",
                    "served_model": MODEL, "ready_timeout": 3600,
                    "request_timeout": 300, "shutdown_timeout": 45,
                    "smoke": {"enabled": True, "prompt": "Reply with OK.",
                              "max_tokens": 8, "timeout": 60}},
        "evaluation": evaluation,
        "acceptance": {"mode":"quality-only", "expected_samples":FROZEN_DATASET_ROWS, "pd_mode":"split",
            "preflight": {
                "assets":{"adapter":"assets-check"},
                  "device_gate":{"adapter":"npu-smi","tool":str(job/'tools/npu-smi'),
                    "wait_seconds":int(payload.get('_fullnet_device_wait_seconds',600)),
                    "host":producer,"required_board_ids":[int(payload.get('board_id',payload.get('selected_devices',{}).get('producer',{}).get('board_id',0)))],
                    "mapping_argv":[VENV_PY,'-B',str(Path(__file__).resolve()),'--mode','mapping',
                        '--payload',json.dumps(payload)]},
                "model_import":{"adapter":"model-import","python":VENV_PY},
                "cleanup":{"adapter":"fleet-evidence","evidence_path":"${RUN}/validation/fleet-cleanup.json"}}},
        "measurements": copy.deepcopy(MEASUREMENTS),
        "kv_gate": {"mode": "cross_host_strict_windows",
                    "consumer_log_mirror": f"http://{consumer}:{ports['log_mirror']}",
                    "relay_base_url": f"http://127.0.0.1:{ports['proxy']}"},
    }


def cross_host_pd_split_probe(run_path, plan_record: dict, config: dict) -> dict:
    """Strict cross-host KV gate: one actual request, both ends' full windows.

    Mirrors the public observer acceptance exactly (request-bound completion
    counters, ack/runtime handoff join, failure-counter veto and failure-line
    scan of appended log windows) plus verified full-window transfers of the
    remote consumer log (source inode/offset/range/sha256 per fetch).
    Public fullnet source is reused read-only; nothing is weakened.
    """
    from fullnet.measurements import (_pd_log_window, _pd_failure_reasons,
                                      _pd_observer_parser, _pd_observer_counters, pd_observer_request_evidence,
                                      _pd_handoff_headers, _pd_ack_endpoint,
                                      _bench_environment,
                                      PREFILL_REQUEST_ID_HEADER,
                                      PREFILL_ACK_ENDPOINT_HEADER)
    run = Path(run_path)
    out = run / "performance"
    out.mkdir(exist_ok=True)
    result = {"probe": "cross_host_pd_split", "mode": "observer+mirrored_windows",
              "proof_status": "NOT_PROVEN", "acceptance": "failed",
              "requests": [], "reasons": []}
    reasons = result["reasons"]
    producer_log = plan_record.get("producer_log")
    if not producer_log or not Path(producer_log).is_file():
        raise RuntimeError("strict KV gate producer log is not bound to the "
                           "validated current producer job: " + str(producer_log))
    producer_log = Path(producer_log)
    mirror = ConsumerLogMirror(plan_record["kv_gate"]["consumer_log_mirror"],
                               run / "logs" / "pd-split-consumer.log")
    gate = plan_record["kv_gate"]
    hosts = plan_record["hosts"]
    ports = plan_record["ports"]
    metrics_urls = {"producer": f"http://{hosts['producer']}:{ports['producer']}/metrics",
                    "consumer": f"http://{hosts['consumer']}:{ports['consumer']}/metrics"}
    relay = gate["relay_base_url"].rstrip("/").removesuffix("/v1")
    timeout = config["service"].get("request_timeout", 300)

    def snapshot() -> dict:
        parser = _pd_observer_parser()
        data = {}
        for role, url in metrics_urls.items():
            with urllib.request.urlopen(url, timeout=120) as response:
                if response.status != 200:
                    raise ValueError(role + " metrics did not return HTTP 200")
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError(role + " metrics exceeds 2 MiB")
            data[role] = raw.decode("utf-8")
        _pd_observer_counters(data["producer"], parser)
        return data

    producer_starts = {}
    whole_before = None
    try:
        _pd_observer_parser()
        identity = config.get("identity", {})
        if any(type(identity.get(key)) is not int or identity[key] != 1
               for key in ("tp", "dp", "pp")):
            raise ValueError("cross-host gate requires explicit TP=DP=PP=1 (parts=1)")
        info = producer_log.stat()
        producer_starts = {"identity": [info.st_dev, info.st_ino], "offset": info.st_size}
        mirror.open()
        whole_before = snapshot()
        root = run.parents[3]
        env = _bench_environment(run, config, root)
        python = config["service"]["argv"][0]
        kwargs = config["evaluation"].get("chat_template_kwargs", {})
        for name, input_tokens, output_tokens in (("prefill_heavy", 4096, 64),
                                                  ("decode_heavy", 128, 1024)):
            folder = out / ("pd-split-" + name)
            folder.mkdir(exist_ok=True)
            record = {"request_class": name, "input_tokens_target": input_tokens,
                      "output_tokens_target": output_tokens}
            result["requests"].append(record)
            dataset = folder / "input.jsonl"
            prepared = subprocess.run([python, "-B", str(root / "scripts/evaluation/prepare_bench_data.py"),
                                       "--model", config["identity"]["weights"], "--tokens", str(input_tokens),
                                       "--output", str(dataset), "--kwargs", json.dumps(kwargs)],
                                      cwd=root, env=env, capture_output=True, text=True, timeout=300)
            (folder / "prepare.stdout").write_text(prepared.stdout, encoding="utf-8")
            (folder / "prepare.stderr").write_text(prepared.stderr, encoding="utf-8")
            if prepared.returncode:
                raise RuntimeError("split probe prompt preparation failed: " + name)
            prompt = json.loads(dataset.read_text().splitlines()[0])["prompt"]
            producer_window_start = producer_starts
            mirror.sync()
            consumer_window_start = mirror.window_start()
            before = snapshot()
            write_json(folder / "metrics-before.json", before)
            body = {"model": config["service"]["served_model"],
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": output_tokens, "temperature": 0, "seed": 0,
                    "ignore_eos": True, "chat_template_kwargs": kwargs}
            request = urllib.request.Request(relay + "/v1/chat/completions", method="POST",
                                             data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(8 * 1024 * 1024 + 1)
                if len(raw) > 8 * 1024 * 1024:
                    raise ValueError("probe response exceeds 8 MiB")
                (folder / "response.json").write_bytes(raw)
                payload = json.loads(raw)
                header_values = _pd_handoff_headers(response.headers)
                record["handoff_headers"] = header_values
                if any(len(values) != 1 for values in header_values.values()):
                    raise ValueError("missing or duplicate runtime handoff response header")
                record.update(http_status=response.status,
                              prefill_req_id=header_values[PREFILL_REQUEST_ID_HEADER][0],
                              ack_endpoint=header_values[PREFILL_ACK_ENDPOINT_HEADER][0],
                              completion_tokens=payload.get("usage", {}).get("completion_tokens"))
            mirror.sync()
            after = snapshot()
            write_json(folder / "metrics-after.json", after)
            proof = pd_observer_request_evidence(before, after,
                                                 prefill_req_id=record["prefill_req_id"],
                                                 ack_endpoint=record["ack_endpoint"])
            record["transfer_evidence"] = proof
            reasons.extend(proof["reasons"])
            _pd_ack_endpoint(record["ack_endpoint"], runtime=True)
            if record["http_status"] != 200 or record["completion_tokens"] != output_tokens:
                reasons.append("request HTTP status or exact completion token contract failed: " + name)
            producer_window = _pd_log_window(producer_log, producer_window_start)
            consumer_window = _pd_log_window(mirror.mirror_path, consumer_window_start)
            write_json(folder / "consumer-window-manifest.json",
                       {"window": consumer_window, "mirror": mirror.manifest()})
            write_json(folder / "producer-window.json", producer_window)
            reasons.extend(_pd_failure_reasons({r: {} for r in ("producer", "consumer")},
                                               {"producer": producer_window,
                                                "consumer": consumer_window}))
            if reasons:
                break
    except Exception as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
    finally:
        if whole_before is not None:
            try:
                whole_after = snapshot()
                write_json(out / "pd-observer-window-metrics.json",
                           {"before": whole_before, "after": whole_after})
            except Exception as exc:
                reasons.append("whole-window metrics failed: " + str(exc))
    if len(result["requests"]) != 2:
        reasons.append("not every split request proved transfer")
    result["reasons"] = list(dict.fromkeys(reasons))
    result["consumer_mirror"] = mirror.manifest()
    result["metrics_urls"] = metrics_urls
    if not reasons:
        result.update(acceptance="passed", proof_status="PROVEN")
    write_json(out / "pd-split-probe.json", result)
    from fullnet.store import state
    state(run, "pd_split_probe", result["acceptance"],
          requests=len(result["requests"]), reasons=result["reasons"])
    if reasons:
        raise RuntimeError("cross-host pd split probe failed: " + "; ".join(result["reasons"]))
    return result


def mirror_fetch(base: str, path: str, params=None, timeout: int = 120) -> dict:
    url = base + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"mirror {path} returned HTTP {response.status}")
        payload = json.loads(response.read(64 * 1024 * 1024 + 1))
    if not isinstance(payload, dict) or "error" in payload:
        raise RuntimeError(f"mirror {path} failed: {payload}")
    return payload


class ConsumerLogMirror:
    """Accumulates a verified remote copy of the consumer engine log."""

    def __init__(self, base: str, mirror_path):
        self.base = base.rstrip("/")
        self.mirror_path = Path(mirror_path)
        self.source_identity = None
        self.source_size_start = None
        self.source_cursor = None
        self.fetched = []

    def open(self) -> dict:
        info = mirror_fetch(self.base, "/info")
        self.source_identity = info["identity"]
        self.source_size_start = info["size"]
        self.source_cursor = self.source_size_start
        return {"identity": self.source_identity, "size": self.source_size_start}

    def sync(self) -> dict:
        if self.source_identity is None:
            raise RuntimeError("mirror not opened")
        if self.source_cursor is None:
            raise RuntimeError("mirror cursor is not initialized")
        cursor = self.source_cursor
        payload = mirror_fetch(self.base, "/window", {"start": cursor})
        if payload["identity"] != self.source_identity:
            raise RuntimeError(f"consumer log identity changed: {payload['identity']}")
        try:
            offset_start = int(payload["offset_start"])
            offset_end = int(payload["offset_end"])
            source_size = int(payload["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"mirror window offsets/size invalid: {payload}") from exc
        if offset_start != cursor:
            raise RuntimeError(
                f"mirror window start mismatch: {offset_start} != cursor {cursor}"
            )
        if offset_start < 0 or offset_end < offset_start:
            raise RuntimeError(
                f"mirror window range invalid: {offset_start}:{offset_end}"
            )
        if source_size < offset_end:
            raise RuntimeError(
                f"mirror window end exceeds source size: {offset_end} > {source_size}"
            )
        expected = offset_end - offset_start
        raw = base64.b64decode(payload["bytes_b64"], validate=True)
        if len(raw) != expected:
            raise RuntimeError(f"mirror range length mismatch: {len(raw)} != {expected}")
        if hashlib.sha256(raw).hexdigest() != payload["sha256"]:
            raise RuntimeError("mirror window sha256 mismatch")
        self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        with self.mirror_path.open("ab") as output:
            info = os.fstat(output.fileno())
            local_identity = [info.st_dev, info.st_ino]
            local_start = output.tell()
            output.write(raw)
            local_end = output.tell()
        self.source_cursor = offset_end
        record = {"source_identity": self.source_identity,
                  "source_offset_start": offset_start,
                  "source_offset_end": offset_end,
                  "source_sha256": payload["sha256"],
                  "source_size": source_size,
                  "local_identity": local_identity,
                  "local_offset_start": local_start,
                  "local_offset_end": local_end,
                  "at": time.time()}
        self.fetched.append(record)
        return record

    def window_start(self) -> dict:
        if not self.fetched:
            raise RuntimeError("mirror has no synced content")
        return {"identity": self.fetched[-1]["local_identity"],
                "offset": self.fetched[-1]["local_offset_end"]}

    def manifest(self) -> dict:
        return {"mirror_path": str(self.mirror_path), "base": self.base,
                "source_identity": self.source_identity,
                "source_size_start": self.source_size_start,
                "source_cursor": self.source_cursor,
                "fetches": self.fetched}


def run_pre_model_prepare(payload, project, job):
    from fullnet.execution import plan, private_environment
    from fullnet.acceptance import run_preflight
    runtime = int(payload['runtime_device'])
    config = build_front_config({**payload,'producer_runtime':runtime}, project, job,
        payload['producer_host'],payload['consumer_host'],payload.get('model_path') or WEIGHTS_REALDIR)
    # One experiment per producer request; existing runs are never overwritten.
    run_id=f"{payload.get('case_id',CASE_PREFIX)}-{payload['request_id']}"
    run=plan(project,config,run_id)
    frozen=read_json(run/'config.json')
    run_preflight(run,frozen,private_environment(run,frozen,project),project)
    write_json(job/'pre-model-preparation.json',{'experiment':str(run),'status':'passed'})
    return 0


def run_mapping(payload, project, job):
    import ctypes
    os.environ.pop('ASCEND_RT_VISIBLE_DEVICES',None)
    os.environ.pop('ASCEND_VISIBLE_DEVICES',None)
    physical=int(payload['physical_id']);out=ctypes.c_int(-1)
    api=ctypes.CDLL('libascendcl.so').aclrtGetUserDevIdByPhyDevId
    api.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
    rc=api(physical,ctypes.byref(out))
    print(json.dumps({'host':payload['producer_host'],'api':'aclrtGetUserDevIdByPhyDevId',
        'visible_unset':True,'source_job':str(job),'rows':[{'physical_id':physical,
        'user_device':out.value,'rc':rc}]}))
    return 0 if rc==0 else 1


def run_front_orchestrator_child(payload: dict, project: Path, job: Path) -> int:
    """The ordinary evaluator worker: fullnet owns the service child.

    The frozen experiment is planned and executed here; run_experiment starts
    the relay+facade service itself (single owner, no port collision) and the
    strict cross-host KV gate runs before the frozen 48-sample evaluation.
    """
    from fullnet.execution import plan as framework_plan, run_experiment
    from fullnet.measurements import collect_performance, collect_profile  # noqa: F401
    producer = payload["producer_host"]
    consumer = payload["consumer_host"]
    model_path = payload.get("model_path") or WEIGHTS_REALDIR
    if not os.path.isdir(model_path):
        model_path = payload.get("weights") or str(project / "assets/weights/pangu-7b")
    payload["model_path"] = model_path
    evidence=payload['model_evidence']['producer']
    run=inside(evidence['experiment'],project,'prepared experiment')
    config=read_json(run/'config.json')
    plan_record = build_plan_record(payload)
    case = run.name
    write_json(job / "evaluation-start.json",
               {"status": "evaluator_started", "experiment": str(run),
                "pid": os.getpid(), "at": time.time()})

    def before_evaluation(run_path, current):
        # Strict cross-host gate: one actual request joined to both ends'
        # verified full measurement windows (public observer acceptance rules
        # plus the mirrored remote consumer log).
        cross_host_pd_split_probe(run_path, plan_record, current)

    result = run_experiment(project, "pangu-7b", case,
                            before_evaluation=before_evaluation,
                            pre_model_handoff=evidence['preflight_receipt'])
    passed=result.get('protocol_pass') is True and result.get('quality_status')!='failed'
    record={'status':'completed_not_accepted' if passed else 'failed',
            'experiment':str(run),'protocol_pass':result.get('protocol_pass'),
            'quality_status':result.get('quality_status'),'samples':result.get('samples'),
            'evaluation':result,'exit':0 if passed else 1,'business_acceptance':'NOT_VALIDATED'}
    write_json(job/'result.json',record)
    return 0 if passed else 1


def build_plan_record(payload: dict) -> dict:
    """Probe binding: hosts, ports, KV gate and the validated producer log."""
    ports = resolve_service_ports(payload)
    producer = payload["producer_host"]
    consumer = payload["consumer_host"]
    evidence = payload.get("model_evidence") or {}
    producer_log = None
    role_evidence = evidence.get("producer") if isinstance(evidence.get("producer"), dict) else {}
    remote_root = role_evidence.get("remote_job_root")
    if remote_root:
        producer_log = str(Path(remote_root) / "logs" / "pd-split-producer.log")
    if not producer_log:
        raise ValueError("payload.model_evidence.producer.remote_job_root is required "
                         "for the strict KV gate producer log binding")
    return {"hosts": {"producer": producer, "consumer": consumer},
            "ports": ports,
            "producer_log": producer_log,
            "kv_gate": {"mode": "cross_host_strict_windows",
                        "consumer_log_mirror": f"http://{consumer}:{ports['log_mirror']}",
                        "relay_base_url": f"http://127.0.0.1:{ports['proxy']}"}}



def run_finalize(payload, project, job):
    """Refresh existing results after external role cleanup; never load a model."""
    if payload.get('_finalizer_child') is not True:
        child = dict(payload, _finalizer_child=True)
        result = subprocess.run([VENV_PY, '-B', str(Path(__file__).resolve()),
            '--mode', 'finalize', '--payload', json.dumps(child)], cwd=project,
            env=dict(os.environ), capture_output=True, text=True, timeout=90)
        (job/'finalize.log').write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError('no-model finalizer failed: ' + result.stderr[-1600:])
        return 0
    run = inside(Path(payload['experiment']), project, 'finalizer experiment')
    cleanup = payload['cleanup_receipt']
    if cleanup.get('_status', {}).get('all_jobs_exited') is not True:
        raise ValueError('external cleanup is incomplete')
    if time.time() - cleanup['_status']['checked_at'] > 900:
        raise ValueError('external cleanup receipt is stale')
    roles = payload['entries']
    if set(roles) != {'producer', 'consumer'}:
        raise ValueError('both cleanup roles are required')
    for role, entry in roles.items():
        item = cleanup.get(entry['request_id'], {})
        resources = item.get('resources', {})
        if (item.get('job') != entry['job'] or item.get('host') != entry['host']
            or item.get('verified') is not True or item.get('state', {}).get('status') != 'exited'
            or any(resources.get(k) is not False for k in
                ['wrapper_alive', 'service_alive', 'owned_group_alive', 'identity_mismatch'])):
            raise ValueError('cleanup role identity or release proof differs')
        ports = payload['service_ports']
        names = ['producer','producer_kv','log_mirror','proxy','front'] if role == 'producer' else ['consumer','consumer_kv']
        for name in names:
            with socket.socket() as sock:
                sock.settimeout(1)
                if sock.connect_ex((entry['host'], ports[name])) == 0:
                    raise ValueError('task listener still active: ' + name)
    evaluator = payload['evaluator_receipt']
    if evaluator.get('exit') != 0 or not evaluator.get('job'):
        raise ValueError('successful evaluator identity is missing')
    sys.path.insert(0, str(project/'src'))
    from fullnet.acceptance import verify_run
    from fullnet.store import utc
    acceptance = read_json(run/'acceptance.json')
    contract = acceptance['contract']
    for name in ['acceptance.json', 'state.json']:
        target = job/('before-' + name)
        if not target.exists(): target.write_bytes((run/name).read_bytes())
    receipt = {'status':'passed', 'run':str(run), 'identity':contract['identity'],
        'devices':contract['devices'], 'observed_at':utc(),
        'source':'fullnet external role cleanup finalizer',
        'source_job':{'job':str(job), 'exit':0, 'run':str(run), 'devices':contract['devices']},
        'service_released':True, 'device_processes':[], 'ports':[],
        'ownership_scope':'this experiment service processes and listeners',
        'role_cleanup':cleanup, 'evaluator_receipt':evaluator}
    target = run/'validation/fleet-cleanup.json'
    if target.exists():
        (job/'previous-fleet-cleanup.json').write_bytes(target.read_bytes())
    staged = target.with_name(target.name + ".finalize-stage")
    staged.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    staged.replace(target)
    result = verify_run(run, read_json(run/'config.json'))
    refreshed = read_json(run/'acceptance.json')
    if refreshed['stages']['cleanup']['status'] != 'passed':
        raise RuntimeError('cleanup acceptance did not pass')
    record = {'status':'ACCEPTANCE_REFRESHED', 'acceptance_refreshed':True,
        'model_started':False, 'request_id':payload['request_id'], 'experiment':str(run),
        'verification':result, 'exit':0}
    write_json(job/'result.json', record)
    return 0


def run_front(payload: dict, project: Path, job: Path) -> int:
    """Outer evaluator supervisor: ONE evaluator child, fullnet owns service.

    Only the evaluator child (plan + run_experiment + strict KV gate + frozen
    evaluation + performance/profile + cleanup) is started here; the service
    child belongs to fullnet's run_experiment, so the facade binds exactly
    once (no port collision).  Role-job cancellation is delegated to the
    control queue (cleanup_owner=control_queue); this supervisor only records
    the delegation and stops its own child.
    """
    producer = payload["producer_host"]
    consumer = payload["consumer_host"]
    env, ipc = common_job_environment(role_env(STACK, "producer", producer,
                                               int(payload.get("producer_runtime", 0))),
                                      project, job, peer_hosts=(producer, consumer))
    env.update(hixl_environment(payload, project, job))
    source = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(project / "src")] +
                                        [v for v in source.split(os.pathsep) if v])
    evaluator = None
    evaluator_log_handle = None
    code = 1
    try:
        evaluator_command = source_exec(CANN_SET_ENV, [
            VENV_PY, "-B", str(Path(__file__).resolve()), "--mode", "evaluator-child",
            "--job-root", str(job), "--payload", json.dumps(payload)])
        evaluator_log_path = job / "front-evaluator.log"
        evaluator_log_handle = evaluator_log_path.open("w", encoding="utf-8")
        evaluator = subprocess.Popen(evaluator_command, cwd=project, env=env,
                                     stdout=evaluator_log_handle,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        write_json(job / "evaluator-process.json",
                   {"pid": evaluator.pid, "pgid": evaluator.pid,
                    "argv": evaluator_command, "log": str(evaluator_log_path),
                    "started_at": time.time()})
        code = evaluator.wait()
    except BaseException:
        code = 1
        raise
    finally:
        if evaluator is not None and evaluator.poll() is None:
            terminate_process(evaluator)
        if evaluator_log_handle is not None:
            evaluator_log_handle.close()
        ipc_status = cleanup_ipc(ipc)
        write_json(job / "cleanup-delegation.json",
                   {"cleanup_owner": payload.get("cleanup_owner", "control_queue"),
                    "note": "role job cancellation is delegated to the control queue; "
                            "this supervisor stops only its own evaluator child",
                    "ipc_cleanup": ipc_status})
    result = {"status": "completed" if code == 0 else "failed",
              "exit": code, "model_started": True,
              "evaluator_pid": evaluator.pid if evaluator else None,
              "evaluator_log": str(job / "front-evaluator.log"),
              "cleanup_owner": payload.get("cleanup_owner", "control_queue"),
              "business_acceptance": "NOT_VALIDATED"}
    try:
        write_json_once(job / "front-result.json", result)
    except FileExistsError:
        pass
    print(json.dumps(result, ensure_ascii=False))
    return code


# Canonical driver alias: the public queue imports the driver module and this
# entry publishes its identity through the same module name when loaded by the
# fleet runner (kept as a documented alias, never a second implementation).
pd_driver_alias = "scripts.ops.fleet_pd_driver"


def main(argv=None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    payload = {}
    for index, item in enumerate(args_list):
        if item == "--payload" and index + 1 < len(args_list):
            try:
                value = json.loads(args_list[index + 1])
            except ValueError:
                value = None
            if isinstance(value, dict):
                payload = value
            break
        try:
            value = json.loads(item)
        except ValueError:
            continue
        if isinstance(value, dict):
            payload = value
            break
        if isinstance(value, list) and value and isinstance(value[0], dict):
            payload = value[0]
            break
    configure_runtime(payload)
    global CASE_PREFIX
    case_id = payload.get("case_id")
    if case_id is not None:
        if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", case_id):
            raise ValueError("payload.case_id is invalid")
        CASE_PREFIX = case_id
    project_value = payload.get("project") or os.environ.get("FULLNET_REMOTE_PROJECT")
    job_value = payload.get("job_root") or os.environ.get("FULLNET_FLEET_JOB_ROOT")
    if not project_value or not job_value:
        print(json.dumps({"status": "failed", "stage": "environ",
                          "detail": "FULLNET_REMOTE_PROJECT/FULLNET_FLEET_JOB_ROOT are required"}))
        return 1
    project = Path(project_value).resolve(strict=True)
    job = inside(Path(job_value), project, "job root")
    mode = payload.get("mode", "prepare")
    if '--mode' in args_list:
        position=args_list.index('--mode')+1
        if position>=len(args_list):raise ValueError('--mode has no value')
        mode=args_list[position]
    child_created = {"value": False}
    try:
        if mode in ("producer", "consumer"):
            payload.setdefault('host', payload['producer_host' if mode == 'producer' else 'consumer_host'])
            payload.setdefault('peer_host', payload['consumer_host' if mode == 'producer' else 'producer_host'])
            return RoleRunner(payload, project, job, child_created).run()
        if mode == "prepare":
            return run_prepare(payload, project, job)
        if mode == 'pre-model-prepare':
            return run_pre_model_prepare(payload, project, job)
        if mode == 'mapping':
            return run_mapping(payload, project, job)
        if mode == 'pre-model-bind':
            from fullnet.acceptance import record_pre_model_handoff
            record_pre_model_handoff(payload['experiment'],payload['model_pid'],payload['model_argv'])
            return 0
        if mode == "front-child":
            child_created["value"] = True
            return run_front_child(payload, project, job)
        if mode == "finalize":
            return run_finalize(payload, project, job)
        if mode == "front":
            return run_front(payload, project, job)
        if mode == "evaluator-child":
            child_created["value"] = True
            return run_front_orchestrator_child(payload, project, job)
        raise ValueError(f"unsupported mode: {mode}")
    except SystemExit as exc:
        return int(exc.code or 0)
    except BaseException as exc:
        result = {"status": "failed", "stage": mode, "error": type(exc).__name__,
                  "detail": str(exc)[:1500],
                  "model_started": child_created["value"],
                  "business_acceptance": "NOT_VALIDATED",
                  "traceback": traceback.format_exc(limit=10)}
        try:
            write_json_once(job / "result.json", result)
        except FileExistsError:
            pass
        print(json.dumps(result, ensure_ascii=False))
        return 1
    finally:
        if mode in ("producer", "consumer"):
            runner_child = getattr(RoleRunner.last_instance, "child", None) \
                if getattr(RoleRunner, "last_instance", None) else None
            if runner_child is not None and runner_child.poll() is None:
                terminate_process(runner_child)


if __name__ == "__main__":
    raise SystemExit(main())
