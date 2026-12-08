import importlib.util
import contextlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('collect_results', BASE / 'scripts/collect_results.py')
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def fixture(root, count=8):
    def put(name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, dict):
            path.write_text(json.dumps(data), encoding='utf-8')
        else:
            path.write_bytes(data.encode() if isinstance(data, str) else data)
        return path
    state = {'status': 'PASS', 'stages': {s: {'status': 'PASS'} for s in collector.STAGES}}
    put('runtime/state.json', state)
    put('runtime/driver.exit', '0\n')
    for stage in ('smoke20', 'profile', 'precision', 'environment', 'deploy', 'cleanup'):
        text = ''.join('iteration %d / 20 | lm loss: 1\n' % i for i in range(1, 21)) if stage in ('smoke20', 'profile') else stage
        put('logs/' + stage + '/001.log', text)
        put('logs/' + stage + '/001.exit', '0\n')
        put('logs/' + stage + '/001.result.json', {'status': 'PASS'})
        if stage in ('smoke20', 'profile'):
            put('logs/' + stage + '/001.process.exit', '0\n')
    for name in ('train.before.yaml', 'train.after.yaml'):
        put('config/' + name, 'train_config: {}\n')
    for mode in ('smoke', 'profile'):
        put('config/' + mode + '.json', {'train_steps': 20, 'profile_ranks': list(range(count))})
        for name in ('effective-args.json', 'effective-check.json', 'preview.json', 'training.json'):
            put(mode + '/' + name, {'status': 'PASS'})
        put(mode + '/output/launch.sh', 'python launch.py --model 3B\n')
    refs = {}
    for name in ('model', 'train', 'accelerate'):
        refs[name] = 'config/source/config/llm/3B/' + name + '.yaml'
        put(refs[name], 'fixture: true\n')
    put('config/source-manifest.json', refs)
    put('config/collection-context.json', {'schema_version': 1, 'recipe': 'full_3b', 'image': 'test:baseline', 'model': {'num_layers': 28}})
    put('artifacts/environment.json', {'torch': 'fixture', 'torch_npu': 'fixture', 'python': 'fixture', 'machine': 'fixture'})
    put('artifacts/cleanup.json', {'status': 'PASS', 'state': 'exited'})
    put('artifacts/results-verified.json', {'status': 'RESULTS_VERIFIED'})
    put('precision/command.json', {'argv': ['python', '-m', 'tools.precision_align.precision_align']})
    put('precision/acceptance.json', {'status': 'PASS'})
    official = root / 'precision/results/run_fixture'
    (official / 'logs').mkdir(parents=True)
    source = BASE / 'tests/fixtures/precision'
    shutil.copyfile(source / 'precision_report.json', official / 'precision_report.json')
    for run in (1, 2):
        shutil.copyfile(source / ('req2_dp2_run%d.log' % run), official / 'logs' / ('req2_dp2_run%d.log' % run))
    records, proof = [], []
    for rank in range(count):
        folder = f'profile/output/profile/step_5/worker/rank_{rank}_2026-12-05_06/host_ascend_pt'
        put(folder + f'/profiler_info_{rank}.json', {'rank_id': rank, 'config': {'common_config': {'schedule': {'active': 2, 'skip_first': 5}}}})
        put(folder + '/profiler_metadata.json', {'fixture': True})
        for name in ('torch.op_range', 'torch.op_mark', 'torch.memory_usage'):
            put(folder + '/FRAMEWORK/' + name, b'\x00\x01fixture\xff')
        put(folder + '/PROF_fixture/host/data/raw.slice', b'host raw')
        put(folder + f'/PROF_fixture/device_{rank}/data/raw.slice', b'device raw')
        put(folder + '/ASCEND_PROFILER_OUTPUT/trace_view.json', '[{"name":"ProfilerStep#6"}]')
        put(folder + '/ASCEND_PROFILER_OUTPUT/kernel_details.csv', f'Step Id,Device_id,Name\n6,{rank},MatMul\n7,{rank},MatMul\n')
        put(folder + '/ASCEND_PROFILER_OUTPUT/additional-export.db', b'\x00officialdb\xff')
        put(folder + '/logs/parser.log', 'export finished\n')
        records.append({'global_rank': rank, 'device': rank, 'metadata': folder + f'/profiler_info_{rank}.json', 'trace': folder + '/ASCEND_PROFILER_OUTPUT/trace_view.json', 'operator_csv': folder + '/ASCEND_PROFILER_OUTPUT/kernel_details.csv'})
        proof.append({'global_rank': rank, 'step_ids': [6, 7]})
    put('profile/manifest.json', {'ranks': records})
    put('artifacts/profile-verification.json', {'status': 'VERIFIED_PROFILE', 'ranks': proof})
    return records


class CollectResultsTests(unittest.TestCase):
    def test_collection_context_accepts_explicit_recipe_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); fixture(root)
            context=root/'config'/'collection-context.json'
            value=json.loads(context.read_text())
            value.update({'features':['attn_conv_ffn=True'],
                          'official_parallel':{'yaml_tensor_parallel':8,'yaml_micro_batch_size':4},
                          'assets':{'reuse_assets':True,'reuse_loaded_image':True}})
            context.write_text(json.dumps(value))
            result=collector.collect(root,root/'delivery')
            self.assertEqual(result['status'],'COMPLETE')
            observed=json.loads((root/'delivery'/'environment.yaml').read_text())
            self.assertEqual(observed['run']['features'],['attn_conv_ffn=True'])

    def test_archive_only_terminal_failure_is_collected_with_recovery_marker(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            state_path = root / 'runtime' / 'state.json'
            state = json.loads(state_path.read_text())
            state.update({'status': 'FAIL', 'active_stage': 'archive'})
            state_path.write_text(json.dumps(state))
            (root / 'runtime' / 'driver.exit').write_text('1\n')
            result = collector.collect(root, root / 'delivery')
            self.assertEqual(result['status'], 'COMPLETE', result['issues'])
            self.assertEqual(result['source_status'], 'FAIL')
            self.assertTrue(result['archive_recovery'])
            self.assertEqual(json.loads((root / 'delivery' / 'files.json').read_text())['archive_recovery'], True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records = fixture(self.root)

    def collect(self):
        return collector.collect(self.root, self.root / 'delivery')

    def test_preserves_all_eight_original_directories_and_bytes(self):
        value = self.collect()
        self.assertEqual(value['status'], 'COMPLETE', value['issues'])
        self.assertEqual(len(value['ranks']), 8)
        with tarfile.open(self.root / 'delivery/profiling-original.tar.gz') as archive:
            roots = set()
            for member in archive.getmembers():
                roots.add(member.name.split('/')[0])
                if member.isfile():
                    entry = next(x for x in value['files'] if x['path'] == 'profiling-original.tar.gz!/' + member.name)
                    self.assertEqual(archive.extractfile(member).read(), (self.root / entry['source']).read_bytes())
            self.assertEqual(len(roots), 8)
        self.assertTrue((self.root / 'delivery/config/smoke/effective-args.json').is_file())
        self.assertTrue((self.root / 'delivery/precision/results/run_fixture/logs/req2_dp2_run2.log').is_file())
        self.assertFalse(any(p.suffix in ('.html', '.zip') for p in (self.root / 'delivery').rglob('*')))

    def test_missing_rank_is_incomplete(self):
        path = self.root / 'profile/manifest.json'
        value = json.loads(path.read_text()); value['ranks'].pop(); path.write_text(json.dumps(value))
        result = self.collect()
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(any('ranks' in s for s in result['issues']))

    def test_missing_trace_is_incomplete_and_other_data_is_retained(self):
        (self.root / self.records[0]['trace']).unlink()
        result = self.collect()
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue((self.root / 'delivery/profiling-original.tar.gz').is_file())
        self.assertTrue(any('trace_view.json' in x for x in result['issues']))

    def test_nonzero_process_exit_is_not_hidden_by_pass_state(self):
        (self.root / 'logs/smoke20/001.process.exit').write_text('1\n')
        self.assertEqual(self.collect()['status'], 'INCOMPLETE')

    def test_missing_process_exit_sidecar_is_allowed(self):
        (self.root / 'logs/smoke20/001.process.exit').unlink()
        self.assertEqual(self.collect()['status'], 'COMPLETE')

    def test_command_returns_nonzero_for_incomplete_delivery(self):
        (self.root / self.records[0]['trace']).unlink()
        args = ['collect_results.py', '--run-root', str(self.root), '--output-dir', str(self.root / 'delivery')]
        with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(), 2)
        self.assertEqual(json.loads((self.root / 'delivery/files.json').read_text(encoding='utf-8'))['status'], 'INCOMPLETE')

    def test_manifest_cannot_read_outside_source_run(self):
        path = self.root / 'profile/manifest.json'
        value = json.loads(path.read_text()); value['ranks'][0]['metadata'] = '../outside.json'; path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'outside run'):
            self.collect()

    def test_empty_raw_capture_is_incomplete(self):
        meta = self.root / self.records[0]['metadata']
        (meta.parent / 'PROF_fixture/host/data/raw.slice').write_bytes(b'')
        self.assertEqual(self.collect()['status'], 'INCOMPLETE')

    def test_active_run_is_rejected_without_creating_output(self):
        (self.root / 'runtime/run.lock').write_text(json.dumps({'pid': os.getpid()}))
        with self.assertRaisesRegex(ValueError, 'run.lock'):
            self.collect()
        self.assertFalse((self.root / 'delivery').exists())

    def test_bad_destinations_and_overwrite_are_rejected(self):
        for dest in (self.root.parent / 'outside', self.root / 'profile/delivery', self.root / 'logs'):
            with self.assertRaises(ValueError):
                collector.collect(self.root, dest)
        self.collect()
        with self.assertRaisesRegex(ValueError, 'exists'):
            self.collect()

    def test_hard_linked_payload_is_rejected(self):
        source = self.root / self.records[0]['trace']
        linked = self.root / 'another-copy'
        try:
            os.link(source, linked)
        except OSError:
            self.skipTest('hard links unavailable')
        with self.assertRaisesRegex(ValueError, 'hard-linked'):
            self.collect()

    def test_owning_pipeline_finalizer_requires_all_closed_stages(self):
        state_path = self.root / 'runtime/state.json'
        state = json.loads(state_path.read_text()); state.update(status='RUNNING', active_stage='archive')
        state_path.write_text(json.dumps(state)); (self.root / 'runtime/run.lock').write_text(json.dumps({'pid': os.getpid()}))
        result = collector.collect(self.root, self.root / 'delivery', finalizer=True)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(result['collection_mode'], 'pipeline_finalizer')
        state['stages']['cleanup']['status'] = 'RUNNING'; state_path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, 'completed'):
            collector.collect(self.root, self.root / 'another-delivery', finalizer=True)

    def test_missing_configuration_and_environment_are_reported(self):
        (self.root / 'config/source-manifest.json').unlink()
        (self.root / 'artifacts/environment.json').unlink()
        result = self.collect()
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(any('source-manifest' in s for s in result['issues']))
        self.assertTrue(any('environment' in s for s in result['issues']))


if __name__ == '__main__':
    unittest.main()
