"""Offline tests for the MiniCopy model adapter."""

from pathlib import Path
import os
import sys
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("MiniCopy requires the optional PyTorch runtime")

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ROOT / "models" / "mini-copy" / "adapters"
LEARNING = Path(os.environ.get("LEARNINGLAB_ROOT",ROOT.parent/"LearningLab")).resolve()
XPU = Path(os.environ.get("XPU_KERNELS_ROOT",ROOT.parent/"xpu-kernels")).resolve()
sys.path.insert(0, str(ADAPTERS))
from mini_copy import DependencyError, MiniCopy  # noqa: E402


def _reference_completion(prompt, steps):
    labs = LEARNING / "labs"
    sys.path.insert(0, str(labs))
    try:
        from copy_format import decode
        from mini_decoder import dec
        blob = bytes.fromhex((LEARNING / "courses" / "quantization" / "copy80.hex").read_text())
        weights = decode(blob, stream=False)
        cache = None
        completion = ""
        for step in range(steps):
            source = prompt if step == 0 else completion[-1:]
            logits, cache = weights.run(source, cache)
            row = logits[-1]
            completion += dec.VOCAB[max(range(len(row)), key=row.__getitem__)]
        return completion
    finally:
        while str(labs) in sys.path:
            sys.path.remove(str(labs))


def _strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


@unittest.skipUnless("LEARNINGLAB_ROOT" in os.environ or (LEARNING/"labs/copy_format.py").is_file(),
                     "optional integration requires LEARNINGLAB_ROOT")
class MiniCopyTests(unittest.TestCase):
    def test_schemes_and_independent_course_reference(self):
        expected = _reference_completion("ABC", 3)
        self.assertEqual(expected, "ABC")
        sizes = {"fp16": 2136, "w4g8": 952, "w4g4": 1176, "w4g8-v1": 992}
        for scheme, size in sizes.items():
            with self.subTest(scheme=scheme):
                model = MiniCopy(LEARNING, scheme=scheme)
                text, evidence = model.generate("ABC", 3)
                self.assertEqual(text, expected)
                self.assertEqual(evidence["device"], "cpu")
                self.assertEqual(evidence["scheme"], scheme)
                self.assertEqual(evidence["file_bytes"], size)
                self.assertEqual(evidence["calls"], 15)
                self.assertEqual(evidence["hits"], 15)
                self.assertEqual(evidence["fallbacks"], 0)
                self.assertEqual(evidence["forward_steps"], 3)
                self.assertEqual(evidence["prompt_tokens"], 3)
                self.assertEqual(evidence["completion_tokens"], 3)
                self.assertEqual(len(evidence["score_top2"]), 3)
                self.assertEqual("".join(x[0] for x in evidence["token_top2"]),text)
                self.assertEqual(evidence["cache_rows"], [3, 4, 5])
                self.assertTrue(all(path.is_absolute() for path in map(Path, model.origins.values())))
                self.assertFalse(any(Path(value).is_absolute() or str(LEARNING) in value
                                     for value in _strings(evidence)))

    def test_cache_is_fresh_and_repeated_input_is_stable(self):
        model = MiniCopy(LEARNING, scheme="fp16")
        first = model.generate("HFD", 2)
        second = model.generate("HFD", 2)
        self.assertEqual(first, second)
        self.assertEqual(first[1]["forward_steps"], 2)
        self.assertEqual(first[1]["calls"], 10)
        self.assertEqual(first[1]["cache_rows"], [3, 4])

    @unittest.skipUnless("XPU_KERNELS_ROOT" in os.environ or (XPU/"src/xpu_kernels").is_dir(),
                         "optional integration requires XPU_KERNELS_ROOT")
    def test_explicit_xpu_golden_is_real_and_has_no_fallback(self):
        model = MiniCopy(LEARNING, scheme="fp16", xpu_root=XPU)
        text, evidence = model.generate("ABC", 2)
        self.assertEqual(text, "AB")
        self.assertEqual(evidence["normalizer"], "xpu_kernels.rms_norm_golden.rms_norm_golden")
        self.assertEqual((evidence["calls"], evidence["hits"], evidence["fallbacks"]), (10, 10, 0))
        self.assertTrue(model.origins["rms_norm_golden"].endswith("rms_norm_golden.py"))

    def test_tolerable_change_does_not_require_bitwise_equal_downstream_inputs(self):
        from unittest.mock import patch
        from check_norm import observe
        net = MiniCopy(LEARNING)
        original = net._normalizer_fn
        def changed(x,weight,*,eps):
            y = original(x,weight,eps=eps)
            return torch.nextafter(y,torch.full_like(y,float("inf")))
        with patch.object(net,"_normalizer_fn",changed):
            _,_,ref,got = observe(net)
        self.assertEqual(len(ref),5)
        for (_,_,x,y),(_,_,v,z) in zip(ref,got):
            self.assertIs(x,v)
            self.assertFalse(torch.equal(y,z))
            torch.testing.assert_close(y,z,rtol=1e-5,atol=2e-6)

    def test_norm_callback_observes_every_real_call(self):
        seen = []

        def on_norm(layer, op, inputs, weight, outputs):
            self.assertEqual(tuple(weight.shape),(8,))
            seen.append((layer, op, tuple(inputs.shape), tuple(outputs.shape),
                         inputs.device.type, outputs.device.type))

        model = MiniCopy(LEARNING, scheme="fp16")
        text, evidence = model.generate("AB", 2, on_norm=on_norm)
        self.assertEqual(len(text), 2)
        self.assertEqual(len(seen), evidence["calls"])
        self.assertEqual(len(seen), 10)
        self.assertEqual([item[:2] for item in seen[:5]],
                         [(0, "norm1"), (0, "norm2"), (1, "norm1"), (1, "norm2"), (2, "norm1")])
        self.assertEqual([item[2] for item in seen[:5]], [(1, 2, 8)] * 5)
        self.assertEqual([item[2] for item in seen[5:]], [(1, 1, 8)] * 5)
        self.assertTrue(all(item[4:] == ("cpu", "cpu") for item in seen))
        with self.assertRaises(TypeError):
            model.generate("AB", 1, on_norm=object())

    def test_invalid_sources_and_requests_fail(self):
        with self.assertRaises(DependencyError):
            MiniCopy(LEARNING / "missing")
        with self.assertRaises(DependencyError):
            MiniCopy(LEARNING, xpu_root=LEARNING)
        with self.assertRaises(ValueError):
            MiniCopy(LEARNING, scheme="int8")
        model = MiniCopy(LEARNING)
        for prompt, tokens in (("", 1), ("ABCDEFGHI", 1), ("A?", 1), ("A", 7), ("A", -1)):
            with self.subTest(prompt=prompt, tokens=tokens):
                with self.assertRaises(ValueError):
                    model.generate(prompt, tokens)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
