"""Generate a verified local HIXL communication-resource endpoint.

This is deliberately a small, CPU-testable wrapper around the CANN 9.2
runtime ABI used by the A5 P/D role.  It does not synthesize an endpoint or
write outside ``<project>/runs``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path


HIXL_SYMBOL = "_ZN4hixl17TransLocalCommResEiRN2ge12AscendStringE"
GRAPH_STRING_SYMBOL = "_ZNK2ge12AscendString9GetStringEv"
LIBRARY_NAMES = ("libacl_rt.so", "libcann_hixl.so", "libgraph.so")


def _inside(path: Path, parent: Path, label: str) -> Path:
    value = path.resolve(strict=False)
    root = parent.resolve(strict=True)
    try:
        value.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be under {root}: {value}") from exc
    return value


def _library_path(cann: Path, name: str) -> Path:
    candidates = (
        cann / "aarch64-linux" / "lib64" / name,
        cann / "lib64" / name,
        cann / "lib" / name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"CANN library {name} is missing under {cann}; checked "
        + ", ".join(str(path) for path in candidates)
    )


def _configure(function, argtypes, restype=ctypes.c_uint32):
    function.argtypes = argtypes
    function.restype = restype
    return function


def _load_libraries(cann: Path, loader):
    paths = {name: _library_path(cann, name) for name in LIBRARY_NAMES}
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    return paths, {
        name: loader(str(path), mode=mode) for name, path in paths.items()
    }


def _parse_resource(raw) -> dict:
    if not raw:
        raise RuntimeError("TransLocalCommRes returned an empty AscendString")
    if isinstance(raw, bytes):
        text = raw.decode("utf-8")
    else:
        text = str(raw)
    try:
        value = json.loads(text)
    except (UnicodeDecodeError, TypeError, ValueError) as exc:
        raise RuntimeError("TransLocalCommRes returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError("HIXL local communication resource must be a JSON object")
    if not value.get("version"):
        raise RuntimeError("HIXL local communication resource has no version")
    if not value.get("net_instance_id"):
        raise RuntimeError("HIXL local communication resource has no net_instance_id")
    endpoints = value.get("endpoint_list")
    if not isinstance(endpoints, list) or not endpoints:
        raise RuntimeError("HIXL local communication resource has no endpoint_list")
    return value


def generate_local_comm_resource(
    project,
    cann,
    output,
    physical_device: int,
    *,
    loader=ctypes.CDLL,
) -> dict:
    """Generate one endpoint JSON for ``physical_device`` using logical 0."""
    project = Path(project).resolve(strict=True)
    runs = (project / "runs").resolve(strict=True)
    cann = Path(cann).resolve(strict=True)
    output = _inside(Path(output), runs, "HIXL output")
    try:
        physical_device = int(physical_device)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"physical device must be an integer: {physical_device!r}") from exc
    if physical_device < 0:
        raise ValueError(f"physical device must be non-negative: {physical_device}")
    output.mkdir(parents=True, exist_ok=True)

    library_paths, libs = _load_libraries(cann, loader)
    acl = libs["libacl_rt.so"]
    hixl = libs["libcann_hixl.so"]
    graph = libs["libgraph.so"]
    logical = 0
    initialized = False
    device_set = False
    try:
        acl_init = _configure(acl.aclInit, [ctypes.c_char_p])
        set_device = _configure(acl.aclrtSetDevice, [ctypes.c_int32])
        get_physical = _configure(
            acl.aclrtGetPhyDevIdByLogicDevId,
            [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)],
        )
        reset_device = _configure(acl.aclrtResetDevice, [ctypes.c_int32])
        finalize = _configure(acl.aclFinalize, [], ctypes.c_uint32)

        if int(acl_init(None)) != 0:
            raise RuntimeError("aclInit failed")
        initialized = True
        if int(set_device(logical)) != 0:
            raise RuntimeError("aclrtSetDevice failed for logical device 0")
        device_set = True
        actual = ctypes.c_int32(-1)
        map_rc = int(get_physical(logical, ctypes.byref(actual)))
        if map_rc != 0 or actual.value != physical_device:
            raise RuntimeError(
                "logical/physical device mismatch: "
                f"logical=0 expected={physical_device} actual={actual.value} rc={map_rc}"
            )

        transfer = _configure(
            getattr(hixl, HIXL_SYMBOL),
            [ctypes.c_int32, ctypes.c_void_p],
        )
        get_string = _configure(
            getattr(graph, GRAPH_STRING_SYMBOL),
            [ctypes.c_void_p],
            ctypes.c_char_p,
        )
        ascend_string = ctypes.create_string_buffer(16)
        transfer_rc = int(transfer(actual.value, ctypes.byref(ascend_string)))
        raw = get_string(ctypes.byref(ascend_string)) if transfer_rc == 0 else None
        if transfer_rc != 0:
            raise RuntimeError(
                f"TransLocalCommRes failed physical={actual.value} rc={transfer_rc}"
            )
        resource = _parse_resource(raw)
        target = output / f"ub_endpoint_npu_{actual.value}.json"
        target.write_text(
            json.dumps(resource, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "status": "generated",
            "logical_device": logical,
            "physical_device": actual.value,
            "version": resource["version"],
            "net_instance_id": resource["net_instance_id"],
            "endpoint_count": len(resource["endpoint_list"]),
            "path": str(target),
            "libraries": {name: str(path) for name, path in library_paths.items()},
        }
    finally:
        if initialized:
            if device_set:
                try:
                    reset_device(logical)
                except Exception:
                    pass
            try:
                finalize()
            except Exception:
                pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--cann", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--physical-device", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        result = generate_local_comm_resource(
            args.project, args.cann, args.output, args.physical_device
        )
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__,
                          "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
