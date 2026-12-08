import importlib.util, json, tempfile, unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('analyze_profile',Path(__file__).resolve().parents[1]/'scripts/analyze_profile.py'); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

class AnalyzeProfileTests(unittest.TestCase):
    def fixture(self, with_window=True):
        root=Path(tempfile.mkdtemp()); out=root/'rank_0'/'ASCEND_PROFILER_OUTPUT'; out.mkdir(parents=True)
        (root/'rank_0'/'profiler_info_0.json').write_text(json.dumps({'rank_id':0}))
        (out/'kernel_details.csv').write_text('Step Id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID\n,skip,Add,AI_CORE,1000,1,1\n6,matmul,MatMul,AI_CORE,1001,3,1\n',encoding='utf-8')
        if with_window:(out/'trace_view.json').write_text(json.dumps([{'name':'ProfilerStep#6','ts':'1000','dur':10}]),encoding='utf-8')
        return root
    def test_empty_step_is_skipped_and_real_window_is_kept(self):
        root=self.fixture(); summary=module.parse(0,root/'rank_0'/'ASCEND_PROFILER_OUTPUT'); self.assertEqual(summary['step_ids'],['6']); self.assertIsNotNone(summary['steps']['6']['window_us'])
    def test_missing_window_is_visible_as_missing(self):
        root=self.fixture(False); summary=module.parse(0,root/'rank_0'/'ASCEND_PROFILER_OUTPUT'); self.assertIsNone(summary['steps']['6']['window_us'])

if __name__=='__main__': unittest.main()
