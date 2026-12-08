import importlib.util, json, tempfile, unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('training_profile',Path(__file__).resolve().parents[1]/'scripts/training_profile.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

class TrainingProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name)
        for n in ('launch.py','python','env','data','tokenizer'): (self.root/n).touch()
        (self.root/'training.log').write_text(''.join(f'iteration {i:8d}/      20\n' for i in range(1,21)),encoding='utf-8')
        (self.root/'train.exit').write_text('0\n',encoding='utf-8')
        (self.root/'config'/'llm').mkdir(parents=True); (self.root/'config'/'llm'/'3B').mkdir(); (self.root/'config'/'llm'/'3B'/'model_3B_seq_4K_train.yaml').write_text('train_config:\n  profile:\n    ranks: all\n',encoding='utf-8')
        self.config=dict(source_root=str(self.root),python=str(self.root/'python'),environment_entry=str(self.root/'env'),data_path=str(self.root/'data'),tokenizer_path=str(self.root/'tokenizer'),profile_yaml=str(self.root/'config'/'llm'/'3B'/'model_3B_seq_4K_train.yaml'),output_root=str(self.root/'output'),world_size=2,profile_ranks=[0,1],profile_step_start=5,profile_step_end=7,train_steps=20,launch_args=['--model','3B','--sequence-lens','4K'],remove_arguments=[])
        events=[{'name':'ProfilerStep#6','ph':'X','ts':'1000','dur':20,'cat':'cpu_op'},{'name':'MatMul','ph':'X','ts':'1001','dur':3,'cat':'kernel','args':{'Task Type':'AI_CORE'}},{'name':'Hccl','ph':'X','ts':'1005','dur':4,'cat':'communication'}]
        (self.root/'trace.json').write_text(json.dumps(events),encoding='utf-8')
        (self.root/'ops.csv').write_text('Step Id,Name,Duration(us)\n6,kernel,3\n',encoding='utf-8')
        (self.root/'ops1.csv').write_text('Step Id,Device_id,Name,Duration(us)\n6,1,kernel,3\n',encoding='utf-8')
        (self.root/'ops.csv').write_text('Step Id,Device_id,Name,Duration(us)\n6,0,kernel,3\n',encoding='utf-8')
        (self.root/'meta.json').write_text(json.dumps({'rank_id':0}),encoding='utf-8')
        (self.root/'meta1.json').write_text(json.dumps({'rank_id':1}),encoding='utf-8')
        self.manifest={'training_exit_code':0,'completed_steps':20,'training_log':'training.log','training_exit':'train.exit','metadata':{'schedule':{'skip_first':5,'wait':0,'warmup':1,'active':1}},'ranks':[{'host':'a','global_rank':0,'local_rank':0,'device':'0','trace':'trace.json','operator_csv':'ops.csv','metadata':'meta.json'},{'host':'a','global_rank':1,'local_rank':1,'device':'1','trace':'trace.json','operator_csv':'ops1.csv','metadata':'meta1.json'}]}

    def test_prepare_uses_yaml_all_ranks_and_no_rank_cli(self):
        p=module.prepare(self.config); self.assertNotIn('--profile-ranks',p['argv']); self.assertIn('set -eo pipefail',p['bash_script']); self.assertIn('set -u',p['bash_script'])
    def test_environment_sources_entry(self):
        self.config['mode']='environment'; p=module.prepare(self.config); self.assertEqual(p['argv'][-1],'--help')
    def test_smoke_disables_profile(self):
        self.config['mode']='smoke'; self.assertIn('--no-profile',module.prepare(self.config)['argv'])
    def test_yaml_required(self):
        self.config['profile_yaml']=str(self.root/'bad.yaml'); (self.root/'bad.yaml').write_text('profile:\n  ranks: 0\n')
        with self.assertRaises(ValueError): module.prepare(self.config)
    def test_top_level_profile_is_not_the_official_setting(self):
        bad=self.root/'config'/'llm'/'3B'/'model_3B_seq_4K_train.yaml'; bad.write_text('profile:\n  ranks: all\ntrain_config:\n  profile:\n    ranks: per_server\n',encoding='utf-8')
        with self.assertRaises(ValueError): module.prepare(self.config)

    def test_nested_train_config_profile_all_is_accepted(self):
        good=self.root/'config'/'llm'/'3B'/'model_3B_seq_4K_train.yaml'; good.write_text('train_config:\n  profile:\n    ranks: all\n',encoding='utf-8')
        self.assertNotIn('--profile-ranks',module.prepare(self.config)['argv'])
    def test_duplicate_rejected(self):
        self.config['launch_args'] += ['--model=other'];
        with self.assertRaises(ValueError): module.prepare(self.config)
    def test_effective_accepts_underscore_and_false_flags(self):
        actual={'train_iters':'20','profile':True,'profile_step_start':'5','profile_step_end':'7','profile_ranks':[0,1],'dynamic_profile':False,'profile_with_stack':False}
        self.assertEqual(module.check_effective(self.config,actual)['status'],'EFFECTIVE_ARGS_MATCH')
    def test_effective_mismatch_rejected(self):
        with self.assertRaises(ValueError): module.check_effective(self.config,{'train_iters':1})
    def test_verify_real_profiler_step_and_metadata(self):
        self.assertEqual(module.verify(self.config,self.manifest,self.root)['status'],'VERIFIED_PROFILE')
    def test_trace_list_and_cpu_only_rejected(self):
        (self.root/'trace.json').write_text(json.dumps([{'name':'ProfilerStep#6','ph':'X','ts':0,'dur':3,'cat':'cpu_op'}]))
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)
    def test_rank_metadata_mismatch_rejected(self):
        (self.root/'meta.json').write_text(json.dumps({'rank_id':1}))
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)
    def test_missing_metadata_rank_rejected(self):
        (self.root/'meta.json').write_text(json.dumps({'device_id':0}))
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)
    def test_device_binding_rejected(self):
        (self.root/'ops.csv').write_text('Step Id,Device_id,Name,Duration(us)\n6,9,kernel,3\n',encoding='utf-8')
        with self.assertRaises(ValueError): module.verify(self.config,self.manifest,self.root)
    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError): module.inside(self.root,'../outside')

if __name__=='__main__': unittest.main()
