"""Small real LLMDataDist producer/consumer communication preflight.

The module imports the installed SDK and torch only inside the real probe.  CPU
tests use fake SDK/torch objects and never claim a hardware pass.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import threading
import time
import urllib.error
import urllib.request


ELEMENTS = 128
BYTES = ELEMENTS * 4
SHAPE = [1, ELEMENTS]
DTYPE_NAME = "DT_FLOAT"


class ProbeError(RuntimeError):
    pass


def _atomic_write(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + ".stage")
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
    stage.replace(path)


def _validate_args(project, role, host, peer_host, http_port, kv_port, endpoint,
                   output, case_id, timeout):
    project = Path(project).resolve(strict=True)
    runs = (project / "runs").resolve(strict=True)
    if role not in ("producer", "consumer"):
        raise ValueError("role must be producer or consumer")
    for name, value in (("host", host), ("peer_host", peer_host), ("case_id", case_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    for name, value in (("http_port", http_port), ("kv_port", kv_port)):
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f"{name} must be an integer in 1..65535")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ValueError("timeout must be positive")
    endpoint = Path(endpoint).resolve(strict=True)
    output = Path(output).resolve(strict=False)
    for value, label in ((endpoint, "endpoint"), (output, "output")):
        try:
            value.relative_to(runs)
        except ValueError as exc:
            raise ValueError(f"{label} must be under project/runs: {value}") from exc
    return project, endpoint, output


def _read_endpoint(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not value.get("version") \
            or not value.get("net_instance_id") \
            or not isinstance(value.get("endpoint_list"), list) \
            or not value["endpoint_list"]:
        raise ProbeError("HIXL endpoint JSON is incomplete")
    return value


def _status_name(value):
    name = getattr(value, "name", None)
    return str(name or value).upper()


def _require_success(status, label):
    if _status_name(status) != "LLM_SUCCESS":
        raise ProbeError(f"{label} overall status was not LLM_SUCCESS: {status!r}")


def _require_cluster_success(overall, statuses, label):
    _require_success(overall, label)
    if not isinstance(statuses, (list, tuple)) or not statuses \
            or any(_status_name(status) != "LLM_SUCCESS" for status in statuses):
        raise ProbeError(f"{label} did not return LLM_SUCCESS for every cluster: {statuses!r}")


def validate_metadata(metadata, case_id, peer_host=None):
    if not isinstance(metadata, dict):
        raise ProbeError("producer metadata is not an object")
    if metadata.get("case_id") != case_id:
        raise ProbeError("producer metadata case_id differs")
    for name in ("cluster_id", "cache_id", "kv_port"):
        if type(metadata.get(name)) is not int or metadata[name] < 0:
            raise ProbeError(f"producer metadata {name} is invalid")
    if not isinstance(metadata.get("host"), str) or not metadata["host"]:
        raise ProbeError("producer metadata host is invalid")
    if peer_host is not None and metadata["host"] != peer_host:
        raise ProbeError("producer metadata host differs from peer host")
    if not 1 <= metadata["kv_port"] <= 65535:
        raise ProbeError("producer metadata kv_port is invalid")
    if metadata.get("shape") != SHAPE or metadata.get("dtype") != DTYPE_NAME:
        raise ProbeError("producer cache descriptor differs from the probe contract")
    return metadata


def verify_values(values):
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        values = values.tolist()
    while isinstance(values, list) and len(values) == 1:
        values = values[0]
    if values != list(range(ELEMENTS)):
        raise ProbeError("consumer cache values differ from producer arange(0..127)")
    return True


def consumer_transfer(datadist, metadata, own_cache, destination, torch_module,
                      cluster_factory, key_factory, case_id):
    """Perform the strict consumer link/pull/value check; CPU-testable."""
    cluster = cluster_factory()
    cluster.remote_cluster_id = metadata["cluster_id"]
    cluster.append_local_ip_info(metadata["local_host"], metadata["local_kv_port"])
    cluster.append_remote_ip_info(metadata["host"], metadata["kv_port"])
    linked = False
    try:
        overall, statuses = datadist.link_clusters([cluster], timeout=3000)
        _require_cluster_success(overall, statuses, "link_clusters")
        linked = True
        key = key_factory(metadata["cluster_id"], metadata["cache_id"], 0)
        datadist.cache_manager.pull_cache(
            key, own_cache, size=BYTES, tensor_num_per_layer=1)
        torch_module.npu.synchronize()
        verify_values(destination)
        overall, statuses = datadist.unlink_clusters([cluster], timeout=3000)
        _require_cluster_success(overall, statuses, "unlink_clusters")
        linked = False
        return {"status": "passed", "cluster_id": metadata["cluster_id"],
                "cache_id": metadata["cache_id"], "elements": ELEMENTS,
                "bytes": BYTES, "case_id": case_id}
    except Exception:
        if linked:
            try:
                datadist.unlink_clusters([cluster], timeout=3000)
            except Exception:
                pass
        raise


def _load_sdk():
    from llm_datadist import (CacheDesc, CacheKeyByIdAndIndex, DataType,
                              LLMClusterInfo, LLMDataDist, LLMRole)
    return CacheDesc, CacheKeyByIdAndIndex, DataType, LLMClusterInfo, LLMDataDist, LLMRole


def _load_torch():
    import torch_npu  # noqa: F401 - registers the NPU backend
    import torch
    return torch


def _config(role, device_id, local_comm_res, host, kv_port):
    _CacheDesc, _Key, _DataType, _Cluster, _Dist, _Role = _load_sdk()
    from llm_datadist import LlmConfig
    config = LlmConfig()
    config.device_id = device_id
    config.enable_cache_manager = True
    config.enable_remote_cache_accessible = True
    config.local_comm_res = json.dumps(local_comm_res, ensure_ascii=False)
    config.transfer_backend = "hixl"
    config.listen_ip_info = f"{host}:{kv_port}"
    return config.generate_options()


def _real_cache(datadist, torch_module, CacheDesc, DataType, role):
    if role == "producer":
        tensor = torch_module.arange(ELEMENTS, dtype=torch_module.float32,
                                     device="npu:0").reshape(SHAPE)
    else:
        tensor = torch_module.zeros(SHAPE, dtype=torch_module.float32, device="npu:0")
    torch_module.npu.synchronize()
    desc = CacheDesc(1, SHAPE, DataType.DT_FLOAT)
    cache = datadist.cache_manager.register_cache(
        desc, [int(tensor.data_ptr())], remote_accessible=True)
    return cache, tensor, desc


def _http_json(url, method="GET", payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ProbeError("probe HTTP response exceeds 1 MiB")
        return response.status, json.loads(raw)


def _wait_metadata(url, case_id, peer_host, deadline):
    last = None
    while time.monotonic() < deadline:
        try:
            status, metadata = _http_json(url, timeout=10)
            if status == 200:
                return validate_metadata(metadata, case_id, peer_host)
            last = f"HTTP {status}"
        except (OSError, ValueError, ProbeError) as exc:
            last = str(exc)
        time.sleep(2)
    raise ProbeError(f"producer metadata was not ready before timeout: {last}")


def _assert_port_free(host, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is None:
                raise ProbeError("Windows lacks SO_EXCLUSIVEADDRUSE")
            sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        raise ProbeError(f"probe port is still occupied: {host}:{port}") from exc
    finally:
        sock.close()


def _producer_server(host, port, metadata, case_id, done_event, state):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            if self.path != "/metadata":
                self.send_error(404)
                return
            body = json.dumps(metadata).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/done":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(size))
                _validate_done(body, metadata, case_id)
                state.update(body)
                done_event.set()
                response = b'{"status":"accepted"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            except Exception as exc:
                self.send_error(400, str(exc))

    server = ThreadingHTTPServer((host, port), Handler)
    return server


def _validate_done(body, metadata, case_id):
    expected = {"case_id": case_id, "status": "passed",
                "cluster_id": metadata["cluster_id"],
                "cache_id": metadata["cache_id"],
                "elements": ELEMENTS, "bytes": BYTES}
    if not isinstance(body, dict) or any(body.get(key) != value
                                         for key, value in expected.items()):
        raise ProbeError("consumer done receipt does not match producer metadata")


def run_probe(project, role, host, peer_host, http_port, kv_port, endpoint, output,
              case_id, timeout=600):
    project, endpoint, output = _validate_args(
        project, role, host, peer_host, http_port, kv_port, endpoint, output,
        case_id, timeout)
    started = time.time()
    result = {"status": "failed", "role": role, "case_id": case_id,
              "pid": os.getpid(), "host": host, "peer_host": peer_host,
              "http_port": http_port, "kv_port": kv_port,
              "endpoint": str(endpoint), "started_at": started}
    datadist = None
    cache = None
    server = None
    cleanup_errors = []
    try:
        endpoint_json = _read_endpoint(endpoint)
        CacheDesc, Key, DataType, ClusterInfo, LLMDataDist, LLMRole = _load_sdk()
        torch = _load_torch()
        role_enum = LLMRole.PROMPT if role == "producer" else LLMRole.DECODER
        cluster_id = 0 if role == "producer" else 1
        options = _config(role, 0, endpoint_json, host, kv_port)
        torch.npu.set_device(0)
        datadist = LLMDataDist(role_enum, cluster_id)
        datadist.init(options)
        cache, tensor, desc = _real_cache(datadist, torch, CacheDesc, DataType, role)
        if role == "producer":
            metadata = {"case_id": case_id, "cluster_id": cluster_id,
                        "cache_id": int(cache.cache_id), "host": host,
                        "kv_port": kv_port, "shape": SHAPE, "dtype": DTYPE_NAME,
                        "endpoint_identity": [endpoint.stat().st_dev, endpoint.stat().st_ino],
                        "net_instance_id": endpoint_json["net_instance_id"],
                        "endpoint_version": endpoint_json["version"],
                        "endpoint_bytes": endpoint.stat().st_size}
            done = threading.Event()
            done_state = {}
            server = _producer_server(host, http_port, metadata, case_id, done, done_state)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            result.update({"metadata": metadata, "http_ready": True})
            if not done.wait(timeout):
                raise ProbeError("consumer did not confirm communication before timeout")
            result.update(done_state)
        else:
            metadata = _wait_metadata(f"http://{peer_host}:{http_port}/metadata",
                                      case_id, peer_host, time.monotonic() + timeout)
            metadata["local_host"] = host
            metadata["local_kv_port"] = kv_port
            def cluster_factory():
                cluster = ClusterInfo()
                cluster.remote_role_type = LLMRole.PROMPT
                return cluster

            transfer = consumer_transfer(
                datadist, metadata, cache, tensor, torch, cluster_factory, Key, case_id)
            _http_json(f"http://{peer_host}:{http_port}/done", method="POST",
                       payload=transfer, timeout=30)
            result.update({"metadata": metadata, "transfer": transfer})
        result["status"] = "passed"
        return result
    except Exception as exc:
        result.update({"error": type(exc).__name__, "detail": str(exc)[:2000]})
        raise
    finally:
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception as exc:
                cleanup_errors.append(f"HTTP server cleanup failed: {exc}")
        if datadist is not None:
            if cache is not None:
                try:
                    datadist.cache_manager.unregister_cache(cache.cache_id)
                except Exception as exc:
                    cleanup_errors.append(f"cache unregister failed: {exc}")
            try:
                datadist.finalize()
            except Exception as exc:
                cleanup_errors.append(f"datadist finalize failed: {exc}")
        try:
            _assert_port_free(host, kv_port)
            if role == "producer":
                _assert_port_free(host, http_port)
            result["ports_released"] = True
        except Exception as exc:
            result["ports_released"] = False
            cleanup_errors.append(f"port release check failed: {exc}")
        if cleanup_errors:
            result["status"] = "failed"
            result["cleanup_error"] = "; ".join(cleanup_errors)[:2000]
        result["finished_at"] = time.time()
        result["elapsed_seconds"] = result["finished_at"] - started
        _atomic_write(output, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--role", choices=("producer", "consumer"), required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--peer-host", required=True)
    parser.add_argument("--http-port", required=True, type=int)
    parser.add_argument("--kv-port", required=True, type=int)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)
    try:
        result = run_probe(**vars(args))
    except Exception:
        return 1
    return 0 if result.get("status") == "passed" and result.get("ports_released") else 1


if __name__ == "__main__":
    raise SystemExit(main())
