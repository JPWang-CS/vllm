import importlib.util, tempfile, unittest, zipfile
from pathlib import Path

spec=importlib.util.spec_from_file_location('archive_compat',Path(__file__).resolve().parents[1]/'scripts/archive_compat.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class ArchiveCompatTests(unittest.TestCase):
    def test_repack_preserves_bytes_and_adds_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'old.zip'; output=root/'new.zip'; mapping=root/'map.json'; readme=root/'README.md'
            with zipfile.ZipFile(source,'w') as z:
                z.writestr('output/profile/step_5/worker/rank_0_date/host_pid_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv',b'csv')
                z.writestr('profile/output/cp_load_monitor/local/rank_0_iter_0.jsonl',b'profile-load')
                z.writestr('precision/output/cp_load_monitor/local/rank_0_iter_0.jsonl',b'precision-load')
                z.writestr('config/a.json',b'{}')
            result=module.repack(source,output,mapping,readme)
            self.assertEqual(result['original_files'],4)
            with zipfile.ZipFile(output) as z:
                self.assertEqual(z.read('profile/rank0/export/kernel_details.csv'),b'csv')
                self.assertEqual(z.read('profile/output/cp_load_monitor/local/rank_0_iter_0.jsonl'),b'profile-load')
                self.assertEqual(z.read('precision/output/cp_load_monitor/local/rank_0_iter_0.jsonl'),b'precision-load')
                self.assertEqual(z.read('config/a.json'),b'{}')
                names=z.namelist()
                self.assertNotIn('profile/rank0',names)
                self.assertIsNone(z.testzip());self.assertTrue(any(x.is_dir() for x in z.infolist()));self.assertTrue(all(x.create_system==0 for x in z.infolist()))

if __name__=='__main__':unittest.main()
