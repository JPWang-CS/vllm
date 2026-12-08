import importlib.util, json, os, shutil, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('pipeline',Path(__file__).resolve().parents[1]/'scripts/pipeline.py'); pipeline=importlib.util.module_from_spec(spec); spec.loader.exec_module(pipeline)
FIXTURE=Path(__file__).resolve().parent/'fixtures'/'precision'

class PipelineTests(unittest.TestCase):
    def test_real_profile_verifier_status_is_normalized_for_pipeline_archive(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'profile').mkdir();(root/'artifacts').mkdir();(root/'profile/manifest.json').write_text('{}')
            flow=pipeline.Flow({'task_root':d,'project_root':d,'tokenizer_path':d+'/tokenizer','port':29680,'recipe':'full_3b'})
            verified={'status':'VERIFIED_PROFILE','ranks':[{'global_rank':r,'step_ids':[6,7]} for r in range(8)]}
            with patch.object(pipeline,'helper',return_value=SimpleNamespace(verify=lambda *a:verified)):
                result=flow.phase('verify',root/'verify.log')
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['verification_status'],'VERIFIED_PROFILE')
            self.assertEqual(json.loads((root/'artifacts/profile-verification.json').read_text())['status'],'VERIFIED_PROFILE')

    def test_archive_uses_raw_collector_after_cleanup_without_analysis(self):
        from test_collect_results import fixture
        with tempfile.TemporaryDirectory() as d:
            task=Path(d);fixture(task)
            state=json.loads((task/'runtime/state.json').read_text());state.update(status='RUNNING',active_stage='archive')
            (task/'runtime/state.json').write_text(json.dumps(state));(task/'runtime/run.lock').write_text(json.dumps({'pid':os.getpid()}))
            flow=pipeline.Flow({'task_root':str(task),'project_root':str(task),'container_name':'pangu-test'})
            flow.command=lambda *args,**kwargs:self.fail('archive must not run training, network or Docker commands')
            result=flow.phase('archive',task/'archive.log')
            self.assertEqual(result['status'],'PASS')
            self.assertTrue(Path(result['profile_archive']).is_file())
            self.assertNotIn('analyze',pipeline.STAGES)
            self.assertLess(pipeline.STAGES.index('cleanup'),pipeline.STAGES.index('archive'))
            self.assertFalse(list((task/'raw-delivery').rglob('*.html')))

    def test_full_3b_recipe_keeps_real_architecture_and_no_engram_override(self):
        c={'recipe':'full_3b','port':29680,'project_root':'/project','tokenizer_path':'/project/tokenizer'}
        value=pipeline.fixed_config(c,'smoke')
        args=value['launch_args']
        self.assertEqual(args[args.index('--num-layers')+1],'28')
        self.assertEqual(args[args.index('--hidden-size')+1],'2048')
        self.assertEqual(args[args.index('--ffn-hidden-size')+1],'9216')
        self.assertEqual(args[args.index('--num-attention-heads')+1],'16')
        self.assertEqual(args[args.index('--num-query-groups')+1],'4')
        self.assertEqual(args[args.index('--kv-channels')+1],'128')
        self.assertEqual(args[args.index('--tensor-model-parallel-size')+1],'4')
        self.assertNotIn('--engram-layer-ids',args)
        self.assertIn('--fix-release-input-after-recompute',args)
        self.assertNotIn('--use-fsdp2',args)
        self.assertEqual(value['remove_arguments'],['tokenizer-not-use-fast'])

    def test_full_7bv6_recipe_keeps_model_features_and_controlled_parallel_contract(self):
        c={'recipe':'full_7bv6','port':29680,'project_root':'/project','tokenizer_path':'/project/tokenizer'}
        value=pipeline.fixed_config(c,'profile'); args=value['launch_args']
        for option,expected in (('--model','7BV6'),('--sequence-lens','4K'),('--num-layers','28'),
                                 ('--hidden-size','4096'),('--ffn-hidden-size','16384'),
                                 ('--num-attention-heads','32'),('--num-query-groups','8'),
                                 ('--kv-channels','128'),('--tensor-model-parallel-size','4'),
                                 ('--global-batch-size','8')):
            self.assertEqual(args[args.index(option)+1],expected)
        self.assertEqual(value['profile_yaml'],pipeline.SOURCE+'/config/llm/7BV6/model_7BV6_seq_4K_train.yaml')
        self.assertIn('attn_conv_ffn=True',value['recipe_contract']['features'])
        self.assertEqual(value['recipe_contract']['official_parallel']['yaml_tensor_parallel'],8)
        self.assertEqual(args[args.index('--micro-batch-size')+1],'1')
        self.assertIn('--mask-compress',args)
        self.assertIn('no-mmap-bin-files',value['remove_arguments'])
        self.assertNotIn('--use-fsdp2',args); self.assertNotIn('--fix-release-input-after-recompute',args)
        self.assertNotIn('--engram-layer-ids',args)

    def test_loaded_image_requires_manifest_and_validates_actual_inspect(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); task=root/'runs'/'next'; task.mkdir(parents=True)
            spec=root/'assets.json'; receipt=root/'receipt.json'; image=root/'image.tar.gz'; manifest=root/'manifest.json'
            objects=[
                {'uri':'obs://b/image.tar.gz','output':str(image),'expected_size':3},
                {'uri':'obs://b/manifest.json','output':str(root/'manifest.asset'),'expected_size':1},
                {'uri':'obs://b/README.md','output':str(root/'README.asset'),'expected_size':1},
            ]
            spec.write_text(json.dumps({'objects':objects})); receipt.write_text(json.dumps({'status':'DOWNLOADED','objects':[{'uri':x['uri'],'output':x['output'],'bytes':x['expected_size']} for x in objects]}))
            manifest.write_text(json.dumps({'image':'img:test','architecture':'arm64','os':'linux','image_bytes':123,'workdir':'/work','command':['bash'],'cann':'9.2','nnal':'2.12','source_branch':'main','source_snapshot':'published'}))
            (root/'manifest.asset').write_bytes(b'x'); (root/'README.asset').write_bytes(b'x')
            c={'task_root':str(task),'project_root':str(root),'image':'img:test','container_name':'pangu-next','assets_spec':str(spec),'assets_receipt':str(receipt),'image_archive':str(image),'image_manifest':str(manifest),'reuse_assets':True,'reuse_loaded_image':True}
            self.assertEqual(pipeline.verify_assets(c)['status'],'PASS')
            flow=object.__new__(pipeline.Flow); flow.c=c; flow.task=task; flow.state={'stages':{}}; flow.resume=False; seen=[]
            flow.command=lambda argv,capture=False: (seen.append(argv) or 'arm64|linux|123') if capture else None
            result=flow.phase('load',task/'load.log')
            self.assertEqual(result['status'],'PASS'); self.assertTrue(any('docker' in x for x in seen[0]))

    def test_precision_uses_official_remove_samples_without_changing_model_recipe(self):
        import sys
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'launch.py').touch();(root/'env.sh').touch();(root/'data').mkdir();(root/'tokenizer').mkdir()
            c=pipeline.fixed_config({'recipe':'full_3b','port':29680,'project_root':d,'tokenizer_path':str(root/'tokenizer')},'smoke')
            c.update(source_root=d,python=sys.executable,environment_entry=str(root/'env.sh'),data_path=str(root/'data'),tokenizer_path=str(root/'tokenizer'))
            original=json.loads(json.dumps(c))
            args=pipeline.precision_training_argv(c,pipeline.helper('training_profile'))
            removed=args[args.index('--remove-arguments')+1].split(',')
            self.assertIn('train-samples',removed);self.assertIn('tokenizer-not-use-fast',removed)
            self.assertNotIn('train-iters',removed);self.assertNotIn('--train-samples',args)
            self.assertEqual(args[args.index('--train-iters')+1],'20')
            self.assertEqual(args[args.index('--num-layers')+1],'28')
            self.assertEqual(args[args.index('--global-batch-size')+1],'8')
            self.assertNotIn('--save-interval',args);self.assertIn('--no-save-ckpt',args)
            self.assertEqual(c,original)

    def test_precision_rejects_wrong_iteration_budget(self):
        class Prepared:
            @staticmethod
            def prepare(c):return {'argv':['python','launch.py','--train-iters','10','--remove-arguments','train-samples']}
        with self.assertRaisesRegex(ValueError,'20 declared iterations'):
            pipeline.precision_training_argv({},Prepared)

    def test_declared_b2_health_rejects_other_model_and_busy_device(self):
        flow=object.__new__(pipeline.Flow);flow.c={'hardware_model':'910B2'}
        idle='\n'.join([f'| {i} 910B2 | OK |' for i in range(8)]+[f'No running processes found in NPU {i}' for i in range(8)])
        flow.command=lambda *a,**k:idle
        flow.health()
        flow.c['hardware_model']='910B3'
        with self.assertRaisesRegex(ValueError,'healthy idle 910B3'):flow.health()
        flow.c['hardware_model']='910B2';flow.command=lambda *a,**k:idle.replace('No running processes found in NPU 7','NPU 7 occupied')
        with self.assertRaisesRegex(ValueError,'healthy idle 910B2'):flow.health()

    def test_real_train_log_has_twenty_steps_and_baseline_metric(self):
        rows=pipeline.train_records(FIXTURE/'req2_dp2_run1.log')
        self.assertEqual(len(rows),20); self.assertEqual(rows[0]['iteration'],1); self.assertEqual(rows[-1]['iteration'],20); self.assertGreater(rows[1]['elapsed_ms'],0)

    def test_real_precision_report_and_hex_runs_pass(self):
        result=pipeline.precision_result(FIXTURE)
        self.assertEqual(result['status'],'PASS'); self.assertEqual(result['steps_per_run'],20); self.assertEqual(result['loss_hex_matches'],20); self.assertEqual(result['grad_hex_matches'],20)

    def test_original_precision_layout_with_logs_subdirectory_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'logs').mkdir(); shutil.copy(FIXTURE/'precision_report.json',root/'precision_report.json'); shutil.copy(FIXTURE/'req2_dp2_run1.log',root/'logs'/'req2_dp2_run1.log'); shutil.copy(FIXTURE/'req2_dp2_run2.log',root/'logs'/'req2_dp2_run2.log')
            self.assertEqual(pipeline.precision_result(root)['status'],'PASS')

    def test_precision_fail_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); shutil.copytree(FIXTURE,root/'precision'); report=root/'precision'/'precision_report.json'; value=json.loads(report.read_text()); value['requirement_2_self_align']['status']='FAIL'; report.write_text(json.dumps(value))
            with self.assertRaises(ValueError): pipeline.precision_result(root/'precision')

    def test_missing_raw_precision_log_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); shutil.copytree(FIXTURE,root/'precision'); (root/'precision'/'req2_dp2_run2.log').unlink()
            with self.assertRaises(FileNotFoundError): pipeline.precision_result(root/'precision')

    def test_raw_hex_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); shutil.copytree(FIXTURE,root/'precision'); p=root/'precision'/'req2_dp2_run2.log'; p.write_text(p.read_text().replace('0x53ff7e40','0x00000000',1))
            with self.assertRaises(ValueError): pipeline.precision_result(root/'precision')

    def test_no_tmux_rejects_run(self):
        with tempfile.TemporaryDirectory() as d:
            task=Path(d); c={'task_root':str(task),'tmux':{'socket':str(task/'tmux.sock'),'session':'pangu-test','binary':'tmux'}}
            with patch.dict(os.environ,{'TMUX':''},clear=False):
                with self.assertRaisesRegex(ValueError,'tmux'): pipeline.Flow(c).run()

    def test_asset_receipt_missing_object_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); specp=root/'assets.json'; receipt=root/'receipt.json'; image=root/'image.tar.gz'; image.write_bytes(b'abc')
            specp.write_text(json.dumps({'objects':[{'uri':'obs://b/image.tar.gz','output':str(image),'expected_size':3},{'uri':'obs://b/manifest.json','output':str(root/'manifest.json'),'expected_size':1},{'uri':'obs://b/README.md','output':str(root/'README.md'),'expected_size':1}]}))
            receipt.write_text(json.dumps({'status':'DOWNLOADED','objects':[{'uri':'obs://b/image.tar.gz','output':str(image),'bytes':3}]}))
            c={'assets_spec':str(specp),'assets_receipt':str(receipt),'project_root':str(root),'image_archive':str(image)}
            with self.assertRaises(ValueError): pipeline.verify_assets(c)

    def test_submit_is_idempotent_for_existing_session(self):
        class FakeFlow:
            def __init__(self,c): self.state={'status':'PASS'}
        c={'tmux':{'binary':'tmux','socket':'/tmp/pangu.sock','session':'pangu-test'},'task_root':'/tmp/pangu-test','container_name':'pangu-test'}
        with patch.object(pipeline,'Flow',FakeFlow), patch.object(pipeline.subprocess,'run') as run:
            self.assertEqual(pipeline.submit(c)['status'],'PASS'); run.assert_not_called()

    def test_resume_load_reuses_prior_loaded_image_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            task=Path(d); logs=task/'logs'/'load'; logs.mkdir(parents=True); (logs/'001.log').write_text('Loaded image: pangu-test:20261205\n'); (logs/'001.exit').write_text('0\n')
            (task/'runtime').mkdir(); (task/'runtime'/'state.json').write_text(json.dumps({'stages':{'load':{'status':'PASS'}}}))
            c={'task_root':str(task),'project_root':str(task),'image':'pangu-test:20261205','container_name':'pangu-test'}; flow=pipeline.Flow(c); flow.resume=True; seen=[]
            def command(argv,capture=False):
                seen.append(argv); return 'arm64 linux' if capture else None
            flow.command=command
            result=flow.phase('load',logs/'002.log')
            self.assertEqual(result['status'],'PASS'); self.assertTrue(any('image' in x for x in seen)); self.assertIn('Loaded image', (logs/'001.log').read_text())

    def test_fresh_asset_rejects_external_output_before_download(self):
        with tempfile.TemporaryDirectory() as d:
            task=Path(d)/'task'; task.mkdir(); outside=Path(d)/'outside.bin'; spec=task/'assets.json'; spec.write_text(json.dumps({'objects':[{'uri':'obs://b/image.tar.gz','output':str(outside),'expected_size':1}]}))
            receipt=task/'receipt.json'; receipt.write_text(json.dumps({'status':'DOWNLOADED','objects':[]})); c={'task_root':str(task),'project_root':str(task),'assets_spec':str(spec),'assets_receipt':str(receipt),'image_archive':str(outside)}; flow=pipeline.Flow(c); flow.command=lambda *args: self.fail('download command must not run')
            with self.assertRaises(ValueError): flow.phase('asset',task/'asset.log')

if __name__=='__main__': unittest.main()
