"""Local MiniCopy adapter backed by the LearningLab teaching decoder."""

import importlib
from pathlib import Path
import sys
import struct

import torch
from torch.nn import functional as F


class DependencyError(RuntimeError):
    """A requested local source tree or public implementation is unavailable."""


def _torch_rms_norm(x, weight, *, eps):
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def _origin(module):
    value = getattr(module, "__file__", None)
    return Path(value).resolve() if value else None


def _load_learning(learning_root):
    root = Path(learning_root).expanduser().resolve()
    labs = root / "labs"
    models = root / "courses" / "models"
    required = {
        "mini_decoder": labs / "mini_decoder.py",
        "copy_format": labs / "copy_format.py",
        "decoder": models / "decoder.py",
        "w4_reference": labs / "w4_reference.py",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise DependencyError("LearningLab public sources missing: " + ", ".join(missing))

    for name, expected in required.items():
        existing = sys.modules.get(name)
        if existing is not None and _origin(existing) != expected.resolve():
            raise DependencyError(f"{name} is already loaded from another checkout")

    old_path = list(sys.path)
    try:
        for path in (str(models), str(labs)):
            if path not in sys.path:
                sys.path.insert(0, path)
        mini_decoder = importlib.import_module("mini_decoder")
        copy_format = importlib.import_module("copy_format")
    except (ImportError, OSError, RuntimeError) as exc:
        raise DependencyError(f"LearningLab imports failed: {exc}") from exc
    finally:
        sys.path[:] = old_path

    for name, expected in required.items():
        module = sys.modules.get(name)
        if module is None or _origin(module) != expected.resolve():
            raise DependencyError(f"{name} was not imported from the selected LearningLab root")
    return mini_decoder, copy_format, root


def _load_xpu(xpu_root):
    root = Path(xpu_root).expanduser().resolve()
    source = root / "src"
    package = source / "xpu_kernels"
    target = package / "rms_norm_golden.py"
    if not (package / "__init__.py").is_file() or not target.is_file():
        raise DependencyError("xpu_root requires src/xpu_kernels/rms_norm_golden.py")
    existing = sys.modules.get("xpu_kernels")
    if existing is not None and _origin(existing) != (package / "__init__.py").resolve():
        raise DependencyError("xpu_kernels is already loaded from another checkout")
    old_path = list(sys.path)
    try:
        sys.path.insert(0, str(source))
        module = importlib.import_module("xpu_kernels.rms_norm_golden")
    except (ImportError, OSError, RuntimeError) as exc:
        raise DependencyError(f"xpu_kernels golden import failed: {exc}") from exc
    finally:
        sys.path[:] = old_path
    if _origin(module) != target.resolve():
        raise DependencyError("xpu_kernels golden was not imported from --xpu-root")
    golden = getattr(module, "rms_norm_golden", None)
    if not callable(golden):
        raise DependencyError("rms_norm_golden is not callable")
    return golden, target.resolve()


def _read_weights(copy_format, root, scheme):
    snapshot = root / "courses" / "quantization" / "copy80.hex"
    if not snapshot.is_file():
        raise DependencyError(f"LearningLab weight snapshot missing: {snapshot}")
    try:
        blob = bytes.fromhex(snapshot.read_text(encoding="ascii"))
        base = copy_format.decode(blob, stream=False)
        if scheme == "fp16":
            selected = blob
        else:
            keep = ("1.v",) if scheme == "w4g8-v1" else ()
            selected = copy_format.encode(base,group=4 if scheme=="w4g4" else 8,keep=keep)
        return selected, copy_format.decode(selected, stream=False), snapshot.resolve()
    except (OSError, ValueError, struct.error) as exc:
        raise DependencyError(f"cannot read MiniCopy weights: {exc}") from exc


def _decoder(mini_decoder, weights):
    model = mini_decoder.MiniDecoder(torch.float32)
    tensors = {"embed": weights.embed, "final_norm": weights.final_norm}
    for layer, values in enumerate(weights.layers):
        for name, matrix in values.items():
            tensors[f"layers.{layer}.{name}"] = matrix
    model.load_state_dict(
        {key: torch.tensor(value, dtype=torch.float32) for key, value in tensors.items()},
        strict=True,
    )
    return model.eval()


class _Normalizer:
    def __init__(self, fn, name, on_norm=None):
        self.fn = fn
        self.name = name
        self.on_norm = on_norm
        self.calls = 0

    def __call__(self, x, weight, layer, op):
        if x.device.type != "cpu":
            raise ValueError("MiniCopy only accepts CPU tensors")
        output = self.fn(x, weight, eps=1e-6)
        if x.shape != output.shape or x.device != output.device or x.dtype != output.dtype:
            raise ValueError("normalization changed the input shape, dtype or device")
        self.calls += 1
        if self.on_norm is not None:
            self.on_norm(layer, op, x, weight, output)
        return output


class MiniCopy:
    """CPU MiniDecoder adapter with explicit local weight and normalizer sources."""

    def __init__(self, learning_root, *, scheme="fp16", xpu_root=None):
        if scheme not in ("fp16", "w4g8", "w4g4", "w4g8-v1"):
            raise ValueError("scheme must be fp16, w4g8, w4g4 or w4g8-v1")
        mini_decoder, copy_format, root = _load_learning(learning_root)
        blob, weights, snapshot = _read_weights(copy_format, root, scheme)
        self._dec = mini_decoder
        self._model = _decoder(mini_decoder, weights)
        self._blob = blob
        self._scheme = scheme
        self._snapshot = snapshot
        self._xpu_root = None if xpu_root is None else Path(xpu_root).expanduser().resolve()
        if xpu_root is None:
            self._normalizer_fn = _torch_rms_norm
            self._normalizer_name = "torch.nn.functional.rms_norm"
            self._normalizer_origin = _origin(F) or Path(F.__file__).resolve()
        else:
            self._normalizer_fn, self._normalizer_origin = _load_xpu(xpu_root)
            self._normalizer_name = "xpu_kernels.rms_norm_golden.rms_norm_golden"

    @property
    def origins(self):
        values = {
            "mini_decoder": str(_origin(sys.modules["mini_decoder"])),
            "copy_format": str(_origin(sys.modules["copy_format"])),
            "snapshot": str(self._snapshot),
        }
        if self._xpu_root is not None:
            values["rms_norm_golden"] = str(self._normalizer_origin)
        return values

    @torch.inference_mode()
    def generate(self, prompt, max_tokens, *, on_norm=None):
        if not isinstance(prompt, str) or not 1 <= len(prompt) <= 8:
            raise ValueError("prompt must contain 1..8 letters from ABCDEFGH")
        if any(char not in self._dec.dec.VOCAB for char in prompt):
            raise ValueError("prompt must contain 1..8 letters from ABCDEFGH")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 0 <= max_tokens <= 6:
            raise ValueError("max_tokens must be an integer from 0 to 6")
        if on_norm is not None and not callable(on_norm):
            raise TypeError("on_norm must be callable or None")

        normalizer = _Normalizer(self._normalizer_fn, self._normalizer_name, on_norm)
        top2, letters, cache_rows = [], [], []
        generated = []
        cache = None
        current = torch.tensor(
            [[self._dec.dec.VOCAB.index(char) for char in prompt]],
            dtype=torch.long,
        )
        for step in range(max_tokens):
            logits, cache = self._model(current, cache=cache, normalizer=normalizer)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            # Match the course decoder: ties go to the lower vocabulary ID.
            values, indices = torch.sort(logits[0, -1], descending=True, stable=True)
            top2.append([float(values[0].item()), float(values[1].item())])
            letters.append([self._dec.dec.VOCAB[int(i)] for i in indices[:2]])
            next_id = int(indices[0].item())
            generated.append(self._dec.dec.VOCAB[next_id])
            cache_rows.append(int(cache.valid.shape[1]))
            current = torch.tensor([[next_id]], dtype=torch.long)

        calls = normalizer.calls
        evidence = {
            "device": "cpu",
            "scheme": self._scheme,
            "file_bytes": len(self._blob),
            "normalizer": normalizer.name,
            "calls": calls,
            "hits": calls,
            "fallbacks": 0,
            "forward_steps": len(top2),
            "prompt_tokens": len(prompt),
            "completion_tokens": len(generated),
            "score_top2": top2,
            "token_top2": letters,
            "cache_rows": cache_rows,
        }
        return "".join(generated), evidence
