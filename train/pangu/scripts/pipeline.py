"""Fixed 8-card PanGu flow: OBS/Docker on host; original training in container."""
import argparse, importlib.util, json, math, os, re, shlex, signal, statistics, subprocess, sys, time, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
SOURCE='/opt/pangu/master'; PYTHON='/usr/local/bin/python3'
STAGES=('asset','load','deploy','environment','smoke20','precision','profile','verify','cleanup','archive')
SCHEDULE={'skip_first':5,'wait':0,'warmup':1,'active':2,'repeat':1}
REMOVE=['tokenizer-not-use-fast','recompute-granularity','recompute-num-layers','use-distributed-optimizer','overlap-param-gather','overlap-grad-reduce','train-samples']
RECIPES={
 'reduced_3b': {
  'label':'减层 3B + Engram', 'model':'3B', 'device':'B2', 'sequence_lens':'4K',
  'num_layers':'4', 'hidden_size':'512', 'ffn_hidden_size':'1536',
  'num_attention_heads':'8', 'num_query_groups':None, 'kv_channels':'64',
  'tensor_model_parallel_size':'4', 'global_batch_size':'8', 'use_fsdp2':True,
  'engram_layer_ids':'2', 'engram_vocab_size':'16384,16384',
  'engram_n_embed_per_ngram':'64', 'use_mhc':None,
  'remove_arguments':REMOVE,
  'precision_tp':4, 'precision_dp':2, 'precision_gbs_multi_dp':4,
 },
 'full_3b': {
  'label':'完整 3B', 'model':'3B', 'device':'B2', 'sequence_lens':'4K',
  'num_layers':'28', 'hidden_size':'2048', 'ffn_hidden_size':'9216',
  'num_attention_heads':'16', 'num_query_groups':'4', 'kv_channels':'128',
  'tensor_model_parallel_size':'4', 'global_batch_size':'8', 'use_fsdp2':False,
  'engram_layer_ids':None, 'engram_vocab_size':None,
  'engram_n_embed_per_ngram':None, 'use_mhc':None, 'fix_release_input_after_recompute':True,
  'remove_arguments':['tokenizer-not-use-fast'],
  'official_flags':{'recompute-granularity':'full','recompute-num-layers':'1','use-distributed-optimizer':True,'overlap-param-gather':True,'overlap-grad-reduce':True},
  'precision_tp':4, 'precision_dp':2, 'precision_gbs_multi_dp':4,
 },
 'full_7bv6': {
  'label':'完整 7B V6', 'model':'7BV6', 'device':'B2', 'sequence_lens':'4K',
  # These values are the official 7BV6 model YAML, not a width reduction.
  'num_layers':'28', 'hidden_size':'4096', 'ffn_hidden_size':'16384',
  'num_attention_heads':'32', 'num_query_groups':'8', 'kv_channels':'128',
  # The source YAML is TP8/MBS4.  This controlled 8-card coverage uses TP4/DP2/GBS8
  # so the existing official precision_align contract remains applicable.
  'tensor_model_parallel_size':'4', 'global_batch_size':'8', 'use_fsdp2':False,
  'micro_batch_size':'1',
  'mask_compress':True,
  'engram_layer_ids':None, 'engram_vocab_size':None,
  'engram_n_embed_per_ngram':None, 'use_mhc':False,
  # Keep the official B2 YAML's distributed optimizer/overlap and disabled
  # recompute. Only select the prepared fast tokenizer and protect the
  # iteration-based precision contract from precision_align's injected samples.
  'remove_arguments':['tokenizer-not-use-fast','train-samples','no-mmap-bin-files'],
  'profile_yaml':SOURCE+'/config/llm/7BV6/model_7BV6_seq_4K_train.yaml',
  'official_parallel':{'yaml_tensor_parallel':8,'yaml_micro_batch_size':4,'yaml_recompute':'disabled'},
  'features':['conv_kernel=3','attn_conv_ffn=True','SWA=127 on odd layers',
              'param_sink_number=128','param_sink_with_value=True',
              'attn_elementwise_gate=True','attn_groupnorm=True','apply_FA_rescale=True',
              'MTP num_total_tokens=2 loss_weight=0.1'],
  'precision_tp':4, 'precision_dp':2, 'precision_gbs_multi_dp':4,
 },
}
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def under(p,root):
 p,root=Path(p).resolve(),Path(root).resolve()
 if not p.is_relative_to(root): raise ValueError('outside project: '+str(p))
 return p
def helper(name):
 spec=importlib.util.spec_from_file_location('pangu_'+name,HERE/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def declaration(path):
 c=read(path);required={'project_root','task_root','image','container_name','assets_spec','assets_receipt','image_archive','credentials_fifo','data_prefix','tokenizer_path','tmux'}
 if required-set(c) or set(c)-required-{'reuse_assets','reuse_loaded_image','image_manifest','port','precision_base_port','schema_version','recipe','hardware_model'}: raise ValueError('invalid flow declaration fields')
 c['recipe']=str(c.get('recipe','reduced_3b'))
 c['hardware_model']=str(c.get('hardware_model','910B3'))
 if c['hardware_model'] not in ('910B2','910B3'):raise ValueError('hardware_model must be 910B2 or 910B3')
 if c['recipe'] not in RECIPES: raise ValueError('unknown recipe: '+c['recipe'])
 for flag in ('reuse_assets','reuse_loaded_image'):
  if flag in c and not isinstance(c[flag],bool): raise ValueError(flag+' must be boolean')
 c['reuse_assets']=bool(c.get('reuse_assets',False))
 c['reuse_loaded_image']=bool(c.get('reuse_loaded_image',False))
 if c['reuse_loaded_image'] and not c['reuse_assets']:
  raise ValueError('reuse_loaded_image requires reuse_assets=true')
 root=Path(c['project_root']).resolve(strict=True);task=under(c['task_root'],root)
 if task==root or not task.is_relative_to(root/'runs'): raise ValueError('task must be beneath project/runs')
 c.update(project_root=str(root),task_root=str(task),_config=str(Path(path).resolve()))
 under(HERE,task)
 for k in ('assets_spec','assets_receipt','image_archive','data_prefix','tokenizer_path'): c[k]=str(under(c[k],root))
 if c['reuse_loaded_image']:
  if not c.get('image_manifest'): raise ValueError('image_manifest required when reuse_loaded_image=true')
  c['image_manifest']=str(under(c['image_manifest'],root))
 c['credentials_fifo']=str(under(c['credentials_fifo'],task))
 if not re.fullmatch(r'pangu-[A-Za-z0-9_.-]+',c['container_name']): raise ValueError('expected task-specific pangu-* container')
 if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:-]+',c['image']): raise ValueError('invalid image tag')
 for k,v in [('port',29680),('precision_base_port',29690)]:
  c[k]=int(c.get(k,v))
  if not 1024<=c[k]<65530: raise ValueError('invalid port')
 d=c['tmux']
 if set(d)!={'binary','socket','session'} or not Path(d['binary']).is_file() or not re.fullmatch(r'[A-Za-z0-9_.-]+',d['session']): raise ValueError('invalid tmux entry')
 d['socket']=str(under(d['socket'],task));return c
def container_path(c,p): return '/task/'+under(p,c['task_root']).relative_to(c['task_root']).as_posix()
def recipe(c):
 r=c.get('recipe','reduced_3b')
 if r not in RECIPES: raise ValueError('unknown recipe: '+r)
 return RECIPES[r]
def fixed_config(c,mode):
 r=recipe(c); args=['--model',r['model'],'--device',r['device'],'--sequence-lens',r['sequence_lens'],'--port',str(c['port']),'--data-cache-url','/task/data-cache','--turbo-save-path','/task/'+mode+'/checkpoints','--no-compile-mindspeed','--is-dataset-from-mr','--simple-blend','inter','--num-workers','2','--no-create-attention-mask-in-dataloader','--num-layers',r['num_layers'],'--hidden-size',r['hidden_size'],'--ffn-hidden-size',r['ffn_hidden_size'],'--num-attention-heads',r['num_attention_heads'],'--kv-channels',r['kv_channels'],'--tensor-model-parallel-size',r['tensor_model_parallel_size'],'--global-batch-size',r['global_batch_size'],'--save-interval','20']
 if r['num_query_groups'] is not None: args += ['--num-query-groups',r['num_query_groups']]
 if r.get('micro_batch_size') is not None: args += ['--micro-batch-size',r['micro_batch_size']]
 if r.get('mask_compress'): args += ['--mask-compress']
 if r['use_fsdp2']: args += ['--use-fsdp2']
 if r.get('fix_release_input_after_recompute'): args += ['--fix-release-input-after-recompute']
 if r['engram_layer_ids'] is not None: args += ['--engram-layer-ids',r['engram_layer_ids'],'--engram-vocab-size',r['engram_vocab_size'],'--engram-n-embed-per-ngram',r['engram_n_embed_per_ngram']]
 if mode=='profile': args+=['--profile-level','level1','--profile-with-cpu','--profile-record-shapes','--profile-with-memory']
 return dict(mode=mode,recipe=c.get('recipe','reduced_3b'),source_root=SOURCE,python=PYTHON,environment_entry='/task/environment.sh',output_root='/task/'+mode+'/output',data_path='/task/data',tokenizer_path='/work/'+Path(c['tokenizer_path']).relative_to(c['project_root']).as_posix(),world_size=8,train_steps=20,profile_yaml=r.get('profile_yaml',SOURCE+'/config/llm/3B/model_3B_seq_4K_train.yaml'),profile_ranks=list(range(8)),profile_step_start=5,profile_step_end=7,profile_with_stack=False,dynamic_profile=False,remove_arguments=r['remove_arguments'],launch_args=args,recipe_contract=r)
def plan(c):
 return {'schema_version':2,'stages':list(STAGES),'task_root':c['task_root'],'container':c['container_name'],'image':c['image'],'helpers':str(HERE),'host_cwd':c['project_root'],'container_cwd':SOURCE,'smoke':fixed_config(c,'smoke'),'profile':fixed_config(c,'profile'),'precision':{'module':'tools.precision_align.precision_align','tool_invocations':1,'runs':2,'steps':20,'requirement':2},'tmux':c['tmux'],'asset_command':[sys.executable,str(HERE/'obs_assets.py'),'download-bundle','--spec',c['assets_spec'],'--credentials-fifo',c['credentials_fifo'],'--receipt',c['assets_receipt']],'load_mode':'reuse_loaded_image' if c.get('reuse_loaded_image') else 'docker_load','load_command':None if c.get('reuse_loaded_image') else ['docker','load','--input',c['image_archive']],'deploy_command':['bash',str(HERE/'deploy_container.sh'),'--project-root',c['project_root'],'--task-root',c['task_root'],'--image',c['image'],'--container-name',c['container_name']]}
def train_records(path):
 text=re.sub(r'\x1b\[[0-9;]*m','',Path(path).read_text(encoding='utf-8',errors='replace'));matches=list(re.finditer(r'\biteration\s+(\d+)\s*/\s*(\d+)\s*\|',text));result={}
 for i,m in enumerate(matches):
  block=re.sub(r'\s+',' ',text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]);step=int(m[1])
  if step in result or int(m[2])!=20: raise ValueError('duplicate step or unexpected iteration count')
  def number(pattern):
   v=re.search(pattern,block)
   if not v or not math.isfinite(float(v[1])): raise ValueError('missing/nonfinite training measurement')
   return float(v[1])
  r={'iteration':step,'elapsed_ms':number(r'elapsed time per iteration \(ms\):\s*([0-9.eE+-]+)'),'loss':number(r'lm loss:\s*([0-9.eE+-]+)')}
  for k,p in [('loss_hex',r'lm loss:.*?\((0x[0-9a-fA-F]+)\)'),('grad_hex',r'grad norm:.*?\((0x[0-9a-fA-F]+)\)')]:
   v=re.search(p,block)
   if v:r[k]=v[1]
  for p in (r'number of skipped iterations:\s*(\d+)',r'number of nan iterations:\s*(\d+)'):
   v=re.search(p,block)
   if v and int(v[1]): raise ValueError('skipped/NaN iteration')
  result[step]=r
 if set(result)!=set(range(1,21)): raise ValueError('training log must contain exactly steps 1..20')
 return [result[i] for i in range(1,21)]
def effective_args(log, recipe_name='reduced_3b'):
 text=Path(log).read_text(encoding='utf-8',errors='replace')
 if 'start cmd:' not in text: raise ValueError('missing official final start cmd')
 lines=[]
 for s in text.split('start cmd:',1)[1].splitlines():
  s=s.strip();lines.append(s[:-1] if s.endswith('\\') else s)
  if not s.endswith('\\'):break
 argv=shlex.split(' '.join(lines));out={};i=0
 while i<len(argv):
  t=argv[i];i+=1
  if t.startswith('--'):
   values=[]
   while i<len(argv) and not argv[i].startswith('--'):values.append(argv[i]);i+=1
   out[t[2:].replace('_','-')]=values if len(values)>1 else values[0] if values else True
 r=RECIPES.get(recipe_name)
 if r is None: raise ValueError('unknown recipe: '+str(recipe_name))
 for k,v in [('num-layers',r['num_layers']),('hidden-size',r['hidden_size']),('ffn-hidden-size',r['ffn_hidden_size']),('num-attention-heads',r['num_attention_heads']),('kv-channels',r['kv_channels']),('tensor-model-parallel-size',r['tensor_model_parallel_size']),('global-batch-size',r['global_batch_size']),('seq-length','4096'),('nproc-per-node','8')]:
  if str(out.get(k))!=v: raise ValueError('effective recipe mismatch: '+k)
 if r.get('micro_batch_size') is not None and str(out.get('micro-batch-size'))!=r['micro_batch_size']: raise ValueError('effective recipe mismatch: micro-batch-size')
 if r.get('mask_compress') and out.get('mask-compress') is not True: raise ValueError('effective recipe mismatch: mask-compress')
 if 'no-mmap-bin-files' in r.get('remove_arguments',[]) and out.get('no-mmap-bin-files') is True: raise ValueError('effective recipe mismatch: no-mmap-bin-files must be removed for mmap data path')
 if r['num_query_groups'] is not None and str(out.get('num-query-groups'))!=r['num_query_groups']: raise ValueError('effective recipe mismatch: num-query-groups')
 if r['use_fsdp2'] and out.get('use-fsdp2') is not True: raise ValueError('effective recipe mismatch: use-fsdp2')
 if not r['use_fsdp2'] and out.get('use-fsdp2') is True: raise ValueError('effective recipe mismatch: use-fsdp2')
 if r.get('fix_release_input_after_recompute') and out.get('fix-release-input-after-recompute') is not True: raise ValueError('effective recipe mismatch: fix-release-input-after-recompute')
 for key,expected in r.get('official_flags',{}).items():
  if str(out.get(key))!=str(expected): raise ValueError('effective official option mismatch: '+key)
 if out.get('bf16') is not True: raise ValueError('effective recipe mismatch: bf16')
 if r['engram_layer_ids'] is None:
  if any(k in out for k in ('engram-layer-ids','engram-vocab-size','engram-n-embed-per-ngram')): raise ValueError('full_3b must not enable Engram')
 elif str(out.get('engram-layer-ids'))!=r['engram_layer_ids'] or str(out.get('engram-vocab-size'))!=r['engram_vocab_size'] or str(out.get('engram-n-embed-per-ngram'))!=r['engram_n_embed_per_ngram']:
  raise ValueError('effective Engram recipe mismatch')
 if 'profile-ranks' in out:
  v=out['profile-ranks'];out['profile-ranks']=[int(x) for x in (v if isinstance(v,list) else str(v).split())]
 if out.get('use-mhc') not in (None,False,'false','False'):raise ValueError('use_mhc must be False')
 return out
def require_healthy_devices(text, model, idle=False):
 if model not in ('910B2','910B3'):raise ValueError('unsupported hardware model')
 if len(re.findall(re.escape(model)+r'\s*\|\s*OK',text))!=8 or (idle and len(re.findall(r'No running processes found in NPU [0-7]',text))!=8):raise ValueError('expected eight healthy '+('idle ' if idle else '')+model+' devices; inspect npu-smi log')

def verify_assets(c):
 items=read(c['assets_spec'])['objects'];receipt=read(c['assets_receipt']);got=receipt.get('objects',[])
 if receipt.get('status')!='DOWNLOADED' or len(items)<3 or len(got)!=len(items):raise ValueError('expected complete declared image/input asset bundle')
 by={x['uri']:x for x in got}
 image_item=None
 for x in items:
  if Path(x['output']).resolve()==Path(c['image_archive']).resolve(): image_item=x;break
 if image_item is None: raise ValueError('image_archive not in declared asset bundle')
 for x in items:
  p=under(x['output'],c['project_root']);r=by.get(x['uri'],{})
  if c.get('reuse_loaded_image') and x is image_item and not p.exists():
   if r.get('bytes')!=x['expected_size']: raise ValueError('loaded image receipt size mismatch')
   continue
  if not p.is_file(): raise ValueError('asset file missing: '+str(p))
  size=p.stat().st_size
  if size!=x['expected_size'] or r.get('bytes')!=size or Path(r.get('output','')).resolve()!=p:raise ValueError('asset file/receipt mismatch')
 return {'status':'PASS','objects':got,'receipt':c['assets_receipt'],'reuse_loaded_image':bool(c.get('reuse_loaded_image'))}
def precision_result(root, recipe_name='reduced_3b'):
 reports=list(Path(root).rglob('precision_report.json'))
 if len(reports)!=1:raise ValueError('expected one fresh official precision report')
 report=read(reports[0]);req=report.get('requirement_2_self_align',{});configs=req.get('configs_tested',[])
 if req.get('status')!='PASS' or report.get('metadata',{}).get('steps')!=20 or len(configs)!=1 or configs[0].get('status')!='PASS':raise ValueError('official precision is not PASS for 20 steps')
 parallel=configs[0].get('parallel',{})
 r=RECIPES.get(recipe_name)
 if r is None or parallel.get('tp')!=r['precision_tp'] or parallel.get('cp',1)!=r.get('precision_cp',1) or parallel.get('dp')!=r['precision_dp'] or report.get('metadata',{}).get('available_npus')!=8:raise ValueError('official precision recipe/world-size contract mismatch')
 details=configs[0].get('step_details',[])
 if len(details)!=20 or {x.get('step') for x in details}!=set(range(1,21)) or not all(x.get('loss_match') and x.get('gradnorm_match') for x in details):raise ValueError('official precision comparison incomplete')
 logroot=reports[0].parent/'logs' if (reports[0].parent/'logs').is_dir() else reports[0].parent
 runs=[train_records(logroot/('req2_dp2_run'+str(i)+'.log')) for i in (1,2)]
 for a,b in zip(*runs):
  for k in ('loss_hex','grad_hex'):
   if not a.get(k) or a[k]!=b.get(k):raise ValueError('raw precision hex mismatch/missing')
 return {'status':'PASS','report':str(reports[0]),'runs':2,'steps_per_run':20,'loss_hex_matches':20,'grad_hex_matches':20,'scope':'official training self alignment'}
def precision_training_argv(config, training):
 # The official precision tool injects train-samples; keep the declared iteration budget.
 c=dict(config);c['output_root']='/task/precision/output'
 c['remove_arguments']=list(c.get('remove_arguments',[]))+['train-samples']
 argv=training.prepare(c)['argv']
 for option in ('--turbo-save-path','--save-interval','--data-cache-url'):
  if option in argv:i=argv.index(option);del argv[i:i+2]
 argv+=['--no-save-ckpt','--data-cache-url','/task/precision/data-cache']
 if argv.count('--train-iters')!=1 or argv[argv.index('--train-iters')+1]!='20':raise ValueError('precision requires exactly 20 declared iterations')
 if '--train-samples' in argv:raise ValueError('precision baseline must use iteration-based training')
 removed=argv[argv.index('--remove-arguments')+1].split(',')
 if 'train-samples' not in removed or 'train-iters' in removed:raise ValueError('precision must remove injected samples and preserve iterations')
 return argv

def inside(action):
 import training_profile as training
 if action=='configure':
  ids=read('/task/config/flow.container.json')
  for name in ('smoke','profile','precision','environment','artifacts','config'):
   target=under(Path('/task')/name,'/task');target.mkdir(exist_ok=True);os.chown(target,ids['host_uid'],ids['host_gid'])
  import yaml,torch,torch_npu,transformers,platform,importlib.metadata
  profile_config=read('/task/config/smoke.json');p=Path(profile_config['profile_yaml']);saved=Path('/task/config');saved.mkdir(exist_ok=True);text=p.read_text(encoding='utf-8');(saved/'train.before.yaml').write_text(text,encoding='utf-8');value=yaml.safe_load(text);value['train_config']['profile']['ranks']='all';p.write_text(yaml.safe_dump(value,sort_keys=False,allow_unicode=True),encoding='utf-8');(saved/'train.after.yaml').write_text(p.read_text(encoding='utf-8'),encoding='utf-8')
  args=profile_config['launch_args'];options={args[i]:args[i+1] for i in range(len(args)-1) if args[i].startswith('--') and not args[i+1].startswith('--')};model,seq,device=options['--model'],options['--sequence-lens'],options['--device']
  paths={'model':p.with_name(f'model_{model}_seq_{seq}.yaml'),'train':p,'accelerate':p.with_name(f'model_{model}_seq_{seq}_device_{device}_accelerate.yaml')};snapshots={}
  for role,source in paths.items():
   source=under(source,SOURCE);dest=saved/'source'/source.relative_to(SOURCE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes());snapshots[role]=str(dest.relative_to('/task'))
  write('/task/config/source-manifest.json',snapshots)
  tokenizer=transformers.AutoTokenizer.from_pretrained(profile_config['tokenizer_path'],use_fast=True,trust_remote_code=True,local_files_only=True)
  if not tokenizer.is_fast or tokenizer.vocab_size!=149600 or tokenizer.eos_token_id!=148900:raise ValueError('expected prepared-data Sophon fast tokenizer: vocab149600 EOS148900')
  write('/task/config/tokenizer-observed.json',{'path':profile_config['tokenizer_path'],'class':type(tokenizer).__name__,'use_fast':True,'vocab_size':tokenizer.vocab_size,'length':len(tokenizer),'bos':tokenizer.bos_token_id,'eos':tokenizer.eos_token_id,'pad':tokenizer.pad_token_id,'sample_ids':tokenizer.encode('Hello world!',add_special_tokens=False)})
  observed={'torch':torch.__version__,'torch_npu':torch_npu.__version__,'transformers':transformers.__version__,'python':platform.python_version(),'machine':platform.machine(),'os':platform.platform(),'torch_file':torch.__file__,'torch_npu_file':torch_npu.__file__,'source_root':SOURCE}
  for name,home in [('cann',Path(os.environ.get('ASCEND_HOME_PATH','/usr/local/Ascend/cann-9.2.0'))),('nnal',Path('/usr/local/Ascend/nnal/atb'))]:
   evidence=[]
   for rel in ('version.cfg','version.info','ascend_toolkit_install.info','atb_version.info'):
    version=home/rel
    if version.is_file() and version.stat().st_size<65536:evidence.append({'path':str(version),'content':version.read_text(encoding='utf-8',errors='replace')})
   observed[name]={'home':str(home),'version_evidence':evidence,'version_status':'recorded' if evidence else 'unavailable'}
  observed['omni']=[{'name':d.metadata['Name'],'version':d.version} for d in importlib.metadata.distributions() if 'omni' in d.metadata.get('Name','').lower()]
  observed['devices']=read('/task/config/device-observed.json');observed['driver']=observed['devices'].get('driver','unavailable')
  write('/task/artifacts/environment.json',observed)
  c=dict(mode='environment',source_root=SOURCE,python=PYTHON,environment_entry='/task/environment.sh',output_root='/task/environment/output');write('/task/config/environment.json',c);v=training.prepare(c);p=Path('/task/environment/output/launch.sh');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v['bash_script'],encoding='utf-8');write('/task/environment/preview.json',v)
 elif action in ('publish-smoke','publish-profile','publish-precision'):
  ids=read('/task/config/flow.container.json')
  for name in (action.split('-',1)[1],'attempts'):
   top=under('/task/'+name,'/task')
   if not top.exists():continue
   for parent,dirs,files in os.walk(top,followlinks=False):
    for item in [Path(parent)]+[Path(parent)/x for x in dirs+files]:
     if not item.is_symlink():under(item,'/task');os.chown(item,ids['host_uid'],ids['host_gid'])
 elif action in ('prepare-smoke','prepare-profile'):
  mode=action.split('-',1)[1];c=read('/task/config/'+mode+'.json');v=training.prepare(c);p=Path(c['output_root'])/'launch.sh';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v['bash_script'],encoding='utf-8');write('/task/'+mode+'/preview.json',v)
 elif action in ('check-smoke','check-profile'):
  mode=action.split('-',1)[1];v=training.check_effective(read('/task/config/'+mode+'.json'),read('/task/'+mode+'/effective-args.json'));write('/task/'+mode+'/effective-check.json',v)
 elif action=='precision':
  c=read('/task/config/smoke.json');argv=precision_training_argv(c,training);port=read('/task/config/flow.container.json')['precision_base_port']
  official=[PYTHON,'-u','-m','tools.precision_align.precision_align','--baseline-cmd',shlex.join(argv),'--feature-cmd',shlex.join(argv),'--parallel-types','dp','--skip-requirements','1,3','--available-npus','8','--gbs-multi-dp',str(c['recipe_contract']['precision_gbs_multi_dp']),'--steps','20','--base-port',str(port),'--output-dir','/task/precision/results'];write('/task/precision/command.json',{'cwd':SOURCE,'argv':official,'training_argv':argv});raise SystemExit(subprocess.run(official,cwd=SOURCE).returncode)
 else:raise ValueError('unknown internal action')

class Flow:
 def __init__(self,c):
  self.c=c;self.task=Path(c['task_root']);self.runtime=under(self.task/'runtime',self.task);self.runtime.mkdir(parents=True,exist_ok=True);self.state_path=self.runtime/'state.json';self.state=read(self.state_path) if self.state_path.exists() else {'status':'NOT_STARTED','stages':{}};self.log=None;self.commands=[];self.owned=False
  marker=self.runtime/'container-owned.json'
  if marker.exists():
   owner=read(marker)
   if owner.get('container')!=c['container_name'] or owner.get('task_root')!=str(self.task):raise ValueError('task container ownership record mismatch')
   self.owned=True
 def command(self,argv,capture=False):
  argv=[str(x) for x in argv];self.commands.append({'argv':argv,'cwd':self.c['project_root']});self.log.write('\n$ '+shlex.join(argv)+'\n');self.log.flush()
  if capture:
   p=subprocess.run(argv,cwd=self.c['project_root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);self.log.write(p.stdout);self.log.flush()
  else:p=subprocess.run(argv,cwd=self.c['project_root'],stdout=self.log,stderr=subprocess.STDOUT,text=True)
  self.commands[-1]['exit_code']=p.returncode
  if p.returncode:
   e=RuntimeError('formal command failed with exit '+str(p.returncode));e.exit_code=p.returncode;raise e
  return p.stdout if capture else None
 def docker(self,args):return ['docker','exec',self.c['container_name'],*args]
 def internal(self,action):
  p=container_path(self.c,Path(__file__).resolve());shell='set -eo pipefail; source /task/environment.sh; cd '+SOURCE+'; exec '+shlex.join([PYTHON,p,'inside',action]);self.command(self.docker(['bash','-c',shell]))
 def health(self):
  s=self.command(['npu-smi','info'],capture=True)
  require_healthy_devices(s,self.c.get('hardware_model','910B3'),idle=True)
 def training_check(self,mode,log):
  rows=train_records(log);v=effective_args(log,self.c.get('recipe','reduced_3b'));folder=self.task/mode;folder.mkdir(exist_ok=True);write(folder/'effective-args.json',v);self.internal('check-'+mode);med=statistics.median(x['elapsed_ms'] for x in rows[1:]);tokens=int(v['global-batch-size'])*int(v['seq-length']);return {'status':'PASS','steps':20,'log':str(log),'records':rows,'median_steps_2_20_ms':med,'tokens_per_step':tokens,'tokens_per_second':tokens/(med/1000),'performance_scope':'no-profile baseline' if mode=='smoke' else 'profile collection, not baseline'}
 def manifest(self,log):
  ranks=[];seen=set()
  for meta in (self.task/'profile').rglob('profiler_info_*.json'):
   v=read(meta);r=int(v['rank_id']);folder=meta.parent/'ASCEND_PROFILER_OUTPUT'
   if r in seen:raise ValueError('duplicate profile rank')
   seen.add(r);common=v['config']['common_config'];schedule=common['schedule']
   if any(schedule.get(k)!=value for k,value in SCHEDULE.items()) or not common.get('record_shapes') or not common.get('profile_memory') or common.get('with_stack') or not any('CPU' in x for x in common['activities']):raise ValueError('actual profiler collection settings mismatch')
   ranks.append({'global_rank':r,'host':os.uname().nodename,'local_rank':r,'device':r,'trace':str((folder/'trace_view.json').relative_to(self.task)),'operator_csv':str((folder/'kernel_details.csv').relative_to(self.task)),'metadata':str(meta.relative_to(self.task))})
  v={'training_exit_code':0,'completed_steps':20,'training_log':str(Path(log).relative_to(self.task)),'training_exit':str(Path(log).with_suffix('.process.exit').relative_to(self.task)),'metadata':{'schedule':SCHEDULE},'ranks':sorted(ranks,key=lambda x:x['global_rank'])};write(self.task/'profile'/'manifest.json',v);return v
 def phase(self,name,log):
  c,t=self.c,self.task
  if name=='asset':
   if not c.get('reuse_assets'):
    for item in read(c['assets_spec'])['objects']:under(item['output'],t)
    self.command(plan(c)['asset_command'])
   return verify_assets(c)
  if name=='load':
   if c.get('reuse_loaded_image'):
    manifest=read(c['image_manifest'])
    required={'image','architecture','os','image_bytes','workdir','command','cann','nnal','source_branch','source_snapshot'}
    if required-set(manifest): raise ValueError('loaded image manifest missing fields: '+','.join(sorted(required-set(manifest))))
    if manifest['image']!=c['image'] or manifest['architecture']!='arm64' or manifest['os']!='linux': raise ValueError('loaded image manifest identity mismatch')
    inspect=self.command(['docker','image','inspect',c['image'],'--format','{{.Architecture}}|{{.Os}}|{{.Size}}'],capture=True).strip()
    fields=inspect.split('|')
    if len(fields)!=3 or fields[0]!='arm64' or fields[1]!='linux' or int(fields[2])!=int(manifest['image_bytes']): raise ValueError('loaded image inspect does not match manifest')
    for key in ('workdir','command','cann','nnal','source_branch','source_snapshot'):
     if manifest[key] in (None,'',[],{}): raise ValueError('loaded image manifest field is empty: '+key)
    return {'status':'PASS','reuse':'loaded image validated by manifest and docker inspect','manifest':c['image_manifest'],'inspect':inspect}
   previous=self.state.get('stages',{}).get('load')
   if getattr(self,'resume',False) and previous:
    evidence=[p for p in sorted((t/'logs'/'load').glob('*.log')) if p.with_suffix('.exit').is_file() and p.with_suffix('.exit').read_text().strip()=='0' and 'Loaded image: '+c['image'] in p.read_text()]
    if not evidence:raise ValueError('prior image load evidence missing')
    result=self.command(['docker','image','inspect',c['image'],'--format','{{.Architecture}} {{.Os}}'],capture=True).strip()
    if result!='arm64 linux':raise ValueError('loaded image architecture mismatch')
    return {'status':'PASS','reuse':'actual prior load log + current image inspect','load_evidence':str(evidence[-1])}
   self.command(plan(c)['load_command'])
  elif name=='deploy':
   self.health();exists=subprocess.run(['docker','inspect',c['container_name']],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
   if exists:
    if not self.owned:raise ValueError('container exists and is not owned by this flow')
    status=self.command(['docker','inspect',c['container_name'],'--format','{{.State.Status}}'],capture=True).strip()
    if status!='exited':raise ValueError('existing task container is still active')
    self.command(['docker','rm',c['container_name']])
   self.owned=True;write(self.runtime/'container-owned.json',{'container':c['container_name'],'task_root':str(t)});self.command(plan(c)['deploy_command'])
  elif name=='environment':
   device_info=self.command(self.docker(['env','LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi/lib64','npu-smi','info']),capture=True)
   require_healthy_devices(device_info,c.get('hardware_model','910B3'))
   for folder in ('config','artifacts','data','data-cache','checkpoints','tmp','cache','home','torch-extensions','triton-cache','precision','smoke','profile','environment'):under(t/folder,t).mkdir(exist_ok=True)
   for suffix in ('.bin','.idx'):
    source=Path(c['data_prefix']+suffix).resolve(strict=True);dest=t/'data'/source.name;target='/work/'+source.relative_to(c['project_root']).as_posix()
    if dest.is_symlink() and os.readlink(dest)!=target:raise ValueError('unexpected data link')
    if dest.exists() and not dest.is_symlink():raise ValueError('data destination must be a controlled link')
    if not dest.is_symlink():dest.symlink_to(target)
   env='''#!/usr/bin/env bash
export HOME=/task/home TMPDIR=/task/tmp XDG_CACHE_HOME=/task/cache HF_HOME=/task/cache/hf PIP_CACHE_DIR=/task/cache/pip TORCH_HOME=/task/cache/torch TORCH_EXTENSIONS_DIR=/task/torch-extensions TRITON_CACHE_DIR=/task/triton-cache TORCHINDUCTOR_CACHE_DIR=/task/cache/inductor PYTHONDONTWRITEBYTECODE=1
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/cann-9.2.0/opp/vendors/omni_training_custom_transformer/bin/set_env.bash
source /usr/local/Ascend/cann-9.2.0/opp/vendors/omni_custom_transformer/bin/set_env.bash
export MASTER_ADDR=127.0.0.1 GPUS_PER_NODE=8 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_NPU_DEVICE_CAPABILITY=8.0
unset TASKSET_CPU_AFFINITY
'''
   (t/'environment.sh').write_text(env,encoding='utf-8');write(t/'config'/'flow.container.json',{'precision_base_port':c['precision_base_port'],'host_uid':os.getuid(),'host_gid':os.getgid()})
   driver=re.search(r'npu-smi\s+([^\s|]+)',device_info)
   write(t/'config'/'device-observed.json',{'driver':driver[1] if driver else 'unavailable','npu_smi_output':device_info})
   r=recipe(c);write(t/'config'/'collection-context.json',{'schema_version':1,'recipe':c.get('recipe','reduced_3b'),'image':c['image'],'source_root':SOURCE,'model':{k:r[k] for k in ('num_layers','hidden_size','ffn_hidden_size','num_attention_heads','num_query_groups','kv_channels','engram_layer_ids')},'features':r.get('features',[]),'official_parallel':r.get('official_parallel',{}),'parallel':{'world_size':8,'tp':int(r['tensor_model_parallel_size']),'dp':r['precision_dp'],'global_batch_size':int(r['global_batch_size']),'micro_batch_size':int(r.get('micro_batch_size','1'))},'assets':{'reuse_assets':bool(c.get('reuse_assets')),'reuse_loaded_image':bool(c.get('reuse_loaded_image')),'image_manifest':c.get('image_manifest')}})
   for mode in ('smoke','profile'):write(t/'config'/(mode+'.json'),fixed_config(c,mode))
   self.internal('configure');self.command(self.docker(['bash','/task/environment/output/launch.sh']))
  elif name in ('smoke20','profile'):
   self.health();mode='smoke' if name=='smoke20' else name;self.internal('prepare-'+mode);self.command(self.docker(['bash','/task/'+mode+'/output/launch.sh']));log.with_suffix('.process.exit').write_text('0\n',encoding='utf-8');self.internal('publish-'+mode);v=self.training_check(mode,log);write(t/mode/'training.json',v)
   if mode=='profile':self.manifest(log)
   return v
  elif name=='precision':
   for leaf in ('data-cache','output','results'):(t/'precision'/leaf).mkdir(parents=True,exist_ok=True)
   self.health();self.internal('precision');self.internal('publish-precision');v=precision_result(t/'precision'/'results',self.c.get('recipe','reduced_3b'));write(t/'precision'/'acceptance.json',v);return v
  elif name=='verify':
   v=helper('training_profile').verify(fixed_config(c,'profile'),read(t/'profile'/'manifest.json'),t);write(t/'artifacts'/'profile-verification.json',v)
   if sorted(x['global_rank'] for x in v['ranks'])!=list(range(8)) or any(x['step_ids']!=[6,7] for x in v['ranks']):raise ValueError('expected actual ranks 0..7 and steps 6,7')
   return {**v,'status':'PASS','verification_status':v['status']}
  elif name=='analyze':
   self.command([sys.executable,str(HERE/'analyze_profile.py'),'--raw-root',str(t/'profile'),'--expected-ranks','0,1,2,3,4,5,6,7','--summary-output',str(t/'artifacts'/'profile-summary.json'),'--timeline-html',str(t/'artifacts'/'profile-timeline.html')]);v=read(t/'artifacts'/'profile-summary.json')
   if v['status']!='collected' or v['rank_ids']!=list(range(8)) or v['common_step_ids']!=['6','7']:raise ValueError('analyzer evidence incomplete')
  elif name=='cleanup':return self.cleanup()
  elif name=='archive':
   write(t/'artifacts'/'results-verified.json',{'status':'RESULTS_VERIFIED','smoke':read(t/'smoke'/'training.json'),'precision':read(t/'precision'/'acceptance.json'),'profile':read(t/'artifacts'/'profile-verification.json'),'cleanup':read(t/'artifacts'/'cleanup.json')})
   output=t/'raw-delivery';number=2
   while output.exists():output=t/('raw-delivery-'+str(number).zfill(3));number+=1
   result=helper('collect_results').collect(t,output,finalizer=True)
   if result['status']!='COMPLETE':raise ValueError('raw delivery incomplete; inspect '+str(output/'files.json'))
   return {'status':'PASS','delivery':str(output),'profile_archive':str(output/'profiling-original.tar.gz'),'file_manifest':str(output/'files.json')}
  return {'status':'PASS'}
 def cleanup(self):
  if not self.owned:return {'status':'PASS','container':'not created by this flow'}
  name=self.c['container_name']
  label=self.command(['docker','inspect',name,'--format','{{ index .Config.Labels "aiinfra.task" }}'],capture=True).strip()
  if label!=self.c['task_root']:raise ValueError('container task label mismatch; refuse cleanup')
  if self.command(['docker','inspect',name,'--format','{{.State.Running}}'],capture=True).strip()=='true':self.command(['docker','stop','--time','20',name])
  status=self.command(['docker','inspect',name,'--format','{{.State.Status}}'],capture=True).strip()
  if status!='exited':raise ValueError('task container not stopped')
  self.health();v={'status':'PASS','container':name,'state':status,'npu_processes':'none on 0..7'};write(self.task/'artifacts'/'cleanup.json',v);return v
 def run(self,resume=False):
  if not os.environ.get('TMUX','').startswith(self.c['tmux']['socket']+','):raise ValueError('run requires declared private tmux')
  self.resume=resume
  (self.runtime/'driver.exit').unlink(missing_ok=True)
  lock=self.runtime/'run.lock'
  if lock.exists():
   old=read(lock)
   if Path('/proc/'+str(old['pid'])).exists():raise ValueError('flow already running')
   if not resume:raise ValueError('stale lock requires explicit --resume')
   lock.unlink()
  fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
  with os.fdopen(fd,'w') as f:json.dump({'pid':os.getpid()},f)
  def stop_requested(signum,frame):raise RuntimeError('pipeline interrupted by signal '+str(signum))
  for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):signal.signal(sig,stop_requested)
  prior=read(self.state_path) if self.state_path.exists() else {'stages':{}}
  if resume and self.state.get('first_error'):
   self.state.setdefault('previous_errors',[]).append(self.state.pop('first_error'))
  self.state.pop('final_cleanup',None)
  self.state.update(status='RUNNING',pid=os.getpid());write(self.task/'plan.json',plan(self.c))
  try:
   for name in STAGES:
    previous=prior.get('stages',{}).get(name)
    if resume and previous and previous.get('status')=='PASS' and name in ('smoke20','precision','profile'):
     if not Path(previous['log']).with_suffix('.exit').read_text().strip()=='0':raise ValueError('resume stage raw exit not zero')
     if name=='precision':precision_result(self.task/'precision'/'results',self.c.get('recipe','reduced_3b'))
     else:
      train_records(previous['log']);effective_args(previous['log'],self.c.get('recipe','reduced_3b'))
      if name=='profile':helper('training_profile').verify(fixed_config(self.c,'profile'),read(self.task/'profile'/'manifest.json'),self.task)
     continue
    folder=self.task/'logs'/name;folder.mkdir(parents=True,exist_ok=True);number=len(list(folder.glob('*.log')))+1;log=folder/f'{number:03}.log';stage_dir=self.task/('smoke' if name=='smoke20' else name)
    if resume and previous and previous.get('status')!='PASS' and name in ('smoke20','precision','profile') and stage_dir.exists():
     dest=self.task/'attempts'/(name+'-'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);stage_dir.rename(dest)
    if name in ('smoke20','precision','profile'):stage_dir.mkdir(parents=True,exist_ok=True)
    self.state['active_stage']=name;self.state['stages'][name]={'status':'RUNNING','log':str(log)};write(self.state_path,self.state);self.commands=[]
    with log.open('w',encoding='utf-8') as self.log:
     try:
      v=self.phase(name,log);v.update(log=str(log),commands=list(self.commands),cwd=self.c['project_root']);log.with_suffix('.exit').write_text('0\n',encoding='utf-8');write(log.with_suffix('.result.json'),v);self.state['stages'][name]=v;write(self.state_path,self.state)
     except Exception as e:
      code=getattr(e,'exit_code',1);log.with_suffix('.exit').write_text(str(code)+'\n',encoding='utf-8');v={'status':'FAIL','error':str(e),'log':str(log),'exit_code':code,'commands':list(self.commands)};write(log.with_suffix('.result.json'),v);self.state['stages'][name]=v;raise
   self.state.update(status='PASS',active_stage=None)
  except Exception as e:self.state.update(status='FAIL',first_error=str(e));raise
  finally:
   if self.owned:
    with (self.runtime/'final-cleanup.log').open('a',encoding='utf-8') as self.log:
     try:self.state['final_cleanup']=self.cleanup()
     except Exception as e:self.state['final_cleanup']={'status':'FAIL','error':str(e)};self.state['status']='FAIL'
   write(self.state_path,self.state);(self.runtime/'driver.exit').write_text('0\n' if self.state['status']=='PASS' else '1\n',encoding='utf-8');lock.unlink(missing_ok=True)
  if self.state['status']!='PASS':raise RuntimeError('final cleanup failed')
  return self.state

def submit(c,resume=False):
 f=Flow(c);d=c['tmux']
 if f.state.get('status')=='PASS':return f.state
 if f.state.get('status')=='FAIL' and not resume:return {'status':'FAIL','next_action':'main review and explicit --resume required','state':str(f.state_path)}
 args=[d['binary'],'-S',d['socket']]
 if subprocess.run(args+['has-session','-t',d['session']],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:return f.state
 Path(d['socket']).parent.mkdir(parents=True,exist_ok=True);cmd=[sys.executable,str(Path(__file__).resolve()),'run','--config',c['_config']]
 if resume:cmd.append('--resume')
 subprocess.run(args+['-f','/dev/null','new-session','-d','-s',d['session'],'-c',c['task_root'],shlex.join(cmd)],check=True)
 return {'status':'SUBMITTED','state':str(f.state_path),'tmux':d}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','submit','run','status','inside']);p.add_argument('internal_action',nargs='?');p.add_argument('--config');p.add_argument('--output');p.add_argument('--resume',action='store_true');a=p.parse_args()
 try:
  if a.action=='inside':inside(a.internal_action);return
  if not a.config:raise ValueError('--config required')
  c=declaration(a.config)
  if a.action=='plan':
   v=plan(c)
   if a.output:write(under(a.output,c['task_root']),v)
  elif a.action=='submit':v=submit(c,a.resume)
  elif a.action=='status':v=Flow(c).state
  else:v=Flow(c).run(a.resume)
  if a.action!='plan':
   v={k:v[k] for k in ('status','active_stage','first_error','next_action','state','tmux','final_cleanup') if k in v}|{'stages':[{'name':k,'status':x.get('status'),'log':x.get('log')} for k,x in v.get('stages',{}).items()]}
  print(json.dumps(v,ensure_ascii=False,indent=2))
 except Exception as e:p.exit(1,'ERROR: '+str(e)+'\n')
if __name__=='__main__':main()
