import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("training_profile", Path(__file__).resolve().parents[1]/"scripts/training_profile.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TrainingProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("launch.py", "python", "env", "data", "tokenizer", "training.log"):
            (self.root/name).touch()
        self.config = dict(source_root=str(self.root), python=str(self.root/"python"),
                           environment_entry=str(self.root/"env"), data_path=str(self.root/"data"),
                           tokenizer_path=str(self.root/"tokenizer"), launch_args=["--model", "test"],
                           world_size=1, profile_ranks=[0], profile_step_start=0, profile_step_end=1, train_steps=2)
        (self.root/"trace.json").write_text(json.dumps({"traceEvents":[{"ph":"X", "cat":"kernel", "ts":0, "dur":3}]}))
        (self.root/"ops.csv").write_text("name,duration\nkernel,3\n")
        self.manifest = dict(training_exit_code=0, completed_steps=2, training_log="training.log",
                             ranks=[dict(host="a", global_rank=0, local_rank=0, device="0", profile_steps=[2], trace="trace.json", operator_csv="ops.csv")])

    def test_prepare_uses_real_entry(self):
        self.assertEqual(module.prepare(self.config)["argv"][1], "launch.py")

    def test_warmup_must_fit(self):
        self.config["train_steps"] = 1
        with self.assertRaises(ValueError): module.prepare(self.config)

    def test_manifest_and_union(self):
        self.assertEqual(module.verify(self.config,self.manifest,self.root)["status"],"VERIFIED_MANIFEST")
        self.assertEqual(module.union_duration([(0,3),(1,5)]),5)

    def test_cpu_only_rejected(self):
        (self.root/"trace.json").write_text(json.dumps([{"ph":"X","cat":"cpu_op","ts":0,"dur":3}]))
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)

    def test_missing_rank_rejected(self):
        self.config["profile_ranks"]=[0,1]
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError): module.inside(self.root,"../outside")

    def test_header_only_rejected(self):
        (self.root/"ops.csv").write_text("name,duration\n")
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)

    def test_step_mismatch_rejected(self):
        self.manifest["ranks"][0]["profile_steps"]=[1]
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)


if __name__ == "__main__":
    unittest.main()
