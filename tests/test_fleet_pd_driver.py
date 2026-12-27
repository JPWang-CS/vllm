"""CPU checks for the real fleet adapter; no server or model calls."""
import importlib.util
import json
from pathlib import Path
import time
import pytest
from scripts.ops import fleet_pd_driver as M

ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('pd_case_fixture',ROOT/'tests/test_cross_host_case.py')
F=importlib.util.module_from_spec(sp);sp.loader.exec_module(F)

@pytest.fixture
def driver(tmp_path):
 project=tmp_path/'project';task=project/'runs/current';(task/'repair').mkdir(parents=True)
 manifest=F.write_pd_manifest(task)
 (task/'repair/CROSS_HOST_CASE.json').write_text(manifest.read_text())
 (task/'repair/role.py').write_text('# fixture')
 (task/'PD_DRIVER_CONFIG.json').write_text(json.dumps({'role_script':'repair/role.py','prepares':{'producer':'prep-p','consumer':'prep-c'},'input_prepare_job':'inputs','expected_samples':48}))
 value=M.Driver(project,task)
 value.frozen_inputs={'dataset':'/fixture/input.jsonl','constants':'/fixture/constants.py',
                      'evaluation_contract':'/fixture/contract.json'}
 return value

def candidate(d,role,n):
 return {'role':role,'host':d.hosts[role],'device_ids':[n],'board_id':n,'physical_id':n,'runtime_device':n,'inventory_at':time.time(),'inventory_proof':{'source':'CPU fixture'}}

def test_intent_preserves_one_json_object_and_role(driver):
 i=driver.intent('producer',candidate(driver,'producer',3))
 assert isinstance(json.loads(i['args'][0]),dict)
 assert json.loads(i['args'][0])['mode']=='producer'
 assert 'pangu' not in i['request_id']


def test_intent_carries_complete_service_ports_and_own_probe_listeners(driver):
 driver.settings['ports']={'producer':24001,'consumer':24002,'producer_kv':24100,
                          'consumer_kv':24200,'log_mirror':24005,'proxy':24003,'front':24004}
 driver.settings['role_payload']={'preflight_ports':{'http':24301,'producer_kv':24400,'consumer_kv':24500}}
 for role in ['producer','consumer']:
  data=json.loads(driver.intent(role,candidate(driver,role,3))['args'][0])
  assert data['service_ports']==driver.settings['ports']
  assert data['_fullnet_ports']['probe_kv']==driver.settings['role_payload']['preflight_ports'][role+'_kv']
  assert ('probe_http' in data['_fullnet_ports']) == (role=='producer')

def test_excluded_device_is_rejected_without_host_or_card_default(driver,monkeypatch):
 config=json.loads((driver.task/'PD_DRIVER_CONFIG.json').read_text())
 host=driver.hosts['producer'];config['excluded_devices']={host:[3]}
 (driver.task/'PD_DRIVER_CONFIG.json').write_text(json.dumps(config))
 value=M.Driver(driver.project,driver.task)
 value._prepare=lambda role:{'status':'CPU_PREPARED'}
 raw={host:{'broker_checked_at':time.time(),'container_query':{
     'mapping':{'exit':0,'stdout':'3 0 0 7 Ascend950DT\n'}}}}
 captured={}
 def eligible(spec,payload,**kwargs):
  captured['spec']=spec
  return {'candidates':{},'rejected':{},'observed_at':kwargs['now']}
 monkeypatch.setattr(M.C,'eligible_candidates',eligible)
 result=value._candidates(['producer'],raw)
 assert captured['spec']['candidates']==[]
 assert result['rejected']['producer'][0]['board_id']==3
 assert 'explicitly excluded' in result['rejected']['producer'][0]['reason']

def test_excluded_devices_default_empty_preserves_candidate_flow(driver,monkeypatch):
 value=driver
 value._prepare=lambda role:{'status':'CPU_PREPARED'}
 host=value.hosts['producer']
 raw={host:{'broker_checked_at':time.time(),'container_query':{
     'mapping':{'exit':0,'stdout':'3 0 0 7 Ascend950DT\n'}}}}
 captured={}
 def eligible(spec,payload,**kwargs):
  captured['spec']=spec
  return {'candidates':spec['candidates'],'rejected':{},'observed_at':kwargs['now']}
 monkeypatch.setattr(M.C,'eligible_candidates',eligible)
 result=value._candidates(['producer'],raw)
 assert captured['spec']['candidates'][0]['board_id']==3
 assert result['rejected']=={}

@pytest.mark.parametrize('excluded',[
 {"10.0.0.1":[-1]}, {"10.0.0.1":["3"]},
 {"10.0.0.1":[True]}, {"10.0.0.1":3}, [],
])
def test_excluded_devices_rejects_invalid_settings(driver,excluded):
 config=json.loads((driver.task/'PD_DRIVER_CONFIG.json').read_text())
 config['excluded_devices']=excluded
 (driver.task/'PD_DRIVER_CONFIG.json').write_text(json.dumps(config))
 with pytest.raises(ValueError,match='excluded_devices'):
  M.Driver(driver.project,driver.task)

def test_pending_request_is_adopted_without_idle_scan(driver,monkeypatch):
 i=driver.intent('producer',candidate(driver,'producer',3))
 folder=driver.task/'fleet/requests';folder.mkdir(parents=True)
 (folder/(i['request_id']+'.json')).write_text(json.dumps(i))
 monkeypatch.setattr(M.R,'fleet_submit',lambda *a,**k:pytest.fail('pending request replayed'))
 assert driver.adopt('producer',i)['adopted']
 assert driver.case.state['entries'][0]['request_id']==i['request_id']

def test_pending_run_does_not_query_nonexistent_job(driver,monkeypatch):
 i=driver.intent('producer',candidate(driver,'producer',3))
 monkeypatch.setattr(driver,'_status',lambda *a,**k:pytest.fail('job not created yet'))
 assert not driver.observe('producer',i)['model_started']

def test_status_cursor_consumes_original_pending_request_once(driver,monkeypatch):
 i=driver.intent('producer',candidate(driver,'producer',3))
 folder=driver.task/'fleet/responses';folder.mkdir(parents=True)
 (folder/(i['request_id']+'.json')).write_text(json.dumps({'submitted':True}))
 pending={'request_id':'status-01','job':i['job'],'status':'pending','response':{},'response_path':'status-01.json'}
 validation={'case_id':driver.case.spec['case_id'],'host':i['host'],'job':i['job'],
             'request_id':i['request_id'],'role':'producer','pid':555,'model_started':True,
             'load_facts':{'weights_loaded':True,'load_lines':['weights loaded']}}
 running={'job':'/remote/'+i['job'],'broker_checked_at':time.time(),
          'state.json':{'status':'running'},
          'process.json':{'pid':123},'validation.json':validation}
 received={**pending,'status':'received','response':running}
 job_calls=[];status_calls=[]
 monkeypatch.setattr(M.R,'fleet_job_status',lambda *args,**kwargs:job_calls.append((args,kwargs)) or pending)
 monkeypatch.setattr(M.R,'fleet_status',lambda *args,**kwargs:status_calls.append((args,kwargs)) or received)

 first=driver.observe('producer',i)
 second=driver.observe('producer',i)
 assert first['model_started'] is False
 assert second['model_started'] is True
 assert len(job_calls)==1
 assert len(status_calls)==1
 assert status_calls[0][0][2]=='status-01'
 assert status_calls[0][1]['wait_seconds']==0
 assert driver.status_requests=={}

def test_interleaved_status_responses_use_running_cache_for_same_observe_round(driver,monkeypatch):
 responses=driver.task/'fleet/responses';responses.mkdir(parents=True)
 entries={}
 for role,board in (('producer',3),('consumer',4)):
  entry=driver.intent(role,candidate(driver,role,board));entries[role]=entry
  (responses/(entry['request_id']+'.json')).write_text(json.dumps({'submitted':True}))
 def running(entry,rid):
  validation={'case_id':driver.case.spec['case_id'],'host':entry['host'],'job':entry['job'],
              'request_id':entry['request_id'],'role':entry['role'],'pid':555,
              'model_started':True,'load_facts':{'weights_loaded':True,'load_lines':['loaded']}}
  return {'request_id':rid,'status':'received','response_path':rid+'.json','response':{
      'job':'/remote/'+entry['job'],'broker_checked_at':time.time(),
      'state.json':{'status':'running'},'validation.json':validation}}
 pending_p={'request_id':'status-p','status':'pending','response':{},'response_path':'status-p.json'}
 pending_c={'request_id':'status-c','status':'pending','response':{},'response_path':'status-c.json'}
 p_running=running(entries['producer'],'status-p-running')
 c_running=running(entries['consumer'],'status-c-running')
 calls={'producer':0,'consumer':0};status_calls=[]
 def job_status(_project,_task,host,_job,wait_seconds=0):
  role='producer' if host==driver.hosts['producer'] else 'consumer';calls[role]+=1
  if role=='producer':return p_running if calls[role]==1 else pending_p
  return pending_c
 def status(_project,_task,rid,wait_seconds=0):
  status_calls.append(rid)
  return c_running if rid=='status-c' else pending_p
 monkeypatch.setattr(M.R,'fleet_job_status',job_status)
 monkeypatch.setattr(M.R,'fleet_status',status)
 first={role:driver.observe(role,entry) for role,entry in entries.items()}
 second={role:driver.observe(role,entry) for role,entry in entries.items()}
 assert first['producer']['model_started'] is True
 assert first['consumer']['model_started'] is False
 assert second['producer']['model_started'] is True
 assert second['consumer']['model_started'] is True
 assert calls=={'producer':2,'consumer':1} and status_calls==['status-c']

def test_status_cache_is_rejected_by_existing_observe_freshness(driver,monkeypatch):
 entry=driver.intent('producer',candidate(driver,'producer',3))
 responses=driver.task/'fleet/responses';responses.mkdir(parents=True)
 (responses/(entry['request_id']+'.json')).write_text(json.dumps({'submitted':True}))
 old={'request_id':'old-status','status':'received','response_path':'old-status.json',
      'response':{'job':'/remote/'+entry['job'],'broker_checked_at':time.time()-181,
                  'state.json':{'status':'running'}}}
 key=(entry['host'],entry['job']);driver.status_cache[key]=old
 monkeypatch.setattr(M.R,'fleet_job_status',lambda *a,**k:{'request_id':'new-status','status':'pending','response':{},'response_path':'new-status.json'})
 assert driver.observe('producer',entry)['model_started'] is False

def test_new_exit_response_clears_running_status_cache(driver,monkeypatch):
 entry=driver.intent('producer',candidate(driver,'producer',3));key=(entry['host'],entry['job'])
 running={'request_id':'running-status','status':'received','response_path':'running.json',
          'response':{'job':'/remote/'+entry['job'],'broker_checked_at':time.time(),'state.json':{'status':'running'}}}
 exited={'request_id':'exit-status','status':'received','response_path':'exit.json',
         'response':{'job':'/remote/'+entry['job'],'broker_checked_at':time.time(),'state.json':{'status':'exited','exit':1}}}
 sequence=iter([running,exited,{'request_id':'pending-status','status':'pending','response':{},'response_path':'pending.json'}])
 monkeypatch.setattr(M.R,'fleet_job_status',lambda *a,**k:next(sequence))
 assert driver._status('producer',entry['job']) is running
 assert key in driver.status_cache
 assert driver._status('producer',entry['job']) is exited
 assert key not in driver.status_cache
 assert driver._status('producer',entry['job'])['status']=='pending'

def test_wrong_original_request_refused(driver):
 i=driver.intent('producer',candidate(driver,'producer',3))
 folder=driver.task/'fleet/requests';folder.mkdir(parents=True)
 (folder/(i['request_id']+'.json')).write_text(json.dumps({**i,'devices':[7]}))
 with pytest.raises(RuntimeError,match='differs'):driver.adopt('producer',i)

def test_second_phase_can_choose_another_common_card(driver,monkeypatch):
 first={'producer':[candidate(driver,'producer',0)],'consumer':[candidate(driver,'consumer',0),candidate(driver,'consumer',2)]}
 second={'producer':[candidate(driver,'producer',0)],'consumer':[candidate(driver,'consumer',2)]}
 driver.first={'candidates':first}
 monkeypatch.setattr(driver,'_inventory',lambda roles:{})
 monkeypatch.setattr(driver,'_candidates',lambda roles,raw:{'candidates':second})
 selected=driver.confirm({r:v[0] for r,v in first.items()},list(first))
 assert selected['consumer']['board_id']==2
 assert driver.case.state['selection']['verified']

def test_complete_terminal_prepare_required(driver,monkeypatch):
 monkeypatch.setattr(driver,'_status',lambda *a,**k:{'response_path':'run-receipt','response':{'submitted':True}})
 assert driver._prepare('producer') is None

def test_board_to_physical_is_parsed_not_equated():
 assert M.mapping('3 0 0 7 Ascend950DT\n3 0 1 8 mcu\n')=={3:7}

def test_model_requires_bound_validation_and_loading_lines(driver,monkeypatch):
 i=driver.intent('producer',candidate(driver,'producer',3))
 folder=driver.task/'fleet/responses';folder.mkdir(parents=True)
 (folder/(i['request_id']+'.json')).write_text(json.dumps({'submitted':True}))
 validation={'case_id':driver.case.spec['case_id'],'host':i['host'],'job':i['job'],'request_id':i['request_id'],'role':'producer','pid':555,'model_started':True,'load_facts':{'weights_loaded':True,'load_lines':['weights loaded 7.51GiB']}}
 raw={'job':'/project/'+i['job'],'broker_checked_at':time.time(),'state.json':{'status':'running'},'process.json':{'pid':123},'validation.json':validation}
 monkeypatch.setattr(driver,'_status',lambda *a,**k:{'response':raw})
 assert driver.observe('producer',i)['pid']==555
 assert driver.observe('producer',i)['model_started']
 validation['job']='another-job'
 assert not driver.observe('producer',i)['model_started']


def write_owned_request(driver,role='consumer',other_case=False):
 i=driver.intent(role,candidate(driver,role,3))
 payload=json.loads(i['args'][0])
 if other_case:payload['case_id']='unrelated-case'
 value={**i,'action':'run','args':[json.dumps(payload)]}
 folder=driver.task/'fleet/requests';folder.mkdir(parents=True,exist_ok=True)
 (folder/(i['request_id']+'.json')).write_text(json.dumps(value))
 return i


def test_recovery_finds_requests_missing_from_case_state(driver, monkeypatch):
 monkeypatch.setattr(M.time, 'time_ns', lambda: 1798387439887905700)
 stale=write_owned_request(driver)
 foreign=write_owned_request(driver,other_case=True)
 assert stale['request_id'] != foreign['request_id']
 owned=driver.owned_requests()
 assert set(owned)=={stale['request_id']}
 assert foreign['request_id'] not in owned

def test_reset_failed_attempt_archives_old_evaluator_artifacts(driver):
 intent=driver.task/'AUTONOMOUS_EVALUATOR_INTENT.json'
 state=driver.task/'AUTONOMOUS_EVALUATOR_STATE.json'
 intent.write_text('{"request_id":"old-evaluator"}')
 state.write_text('{"status":"failed","request_id":"old-evaluator"}')
 requests=driver.task/'fleet/requests';responses=driver.task/'fleet/responses'
 requests.mkdir(parents=True);responses.mkdir(parents=True)
 request_path=requests/'old-run.json';response_path=responses/'old-run.json'
 request_path.write_text('{"request_id":"old-run"}')
 response_path.write_text('{"status":"running"}')
 request_before=request_path.read_text();response_before=response_path.read_text()

 driver.reset_failed_attempt()

 assert not intent.exists()
 assert not state.exists()
 intent_archives=list(driver.task.glob('AUTONOMOUS_EVALUATOR_INTENT.before-recovery-*.json'))
 state_archives=list(driver.task.glob('AUTONOMOUS_EVALUATOR_STATE.before-recovery-*.json'))
 assert len(intent_archives)==len(state_archives)==1
 assert intent_archives[0].read_text()=='{"request_id":"old-evaluator"}'
 assert state_archives[0].read_text()=='{"status":"failed","request_id":"old-evaluator"}'
 assert request_path.read_text()==request_before
 assert response_path.read_text()==response_before


def test_prepare_cleans_stale_but_retains_pending_current_intent(driver,monkeypatch):
 stale=write_owned_request(driver)
 current=write_owned_request(driver,'producer')
 cleaned=[];monkeypatch.setattr(driver,'_cleanup',lambda entries:cleaned.extend(entries))
 result=driver.prepare_attempt({}, {'producer':current})
 assert cleaned==[stale['request_id']]
 assert result['retained_requests']==[current['request_id']]


def test_cleanup_waits_for_process_exit_not_only_job_state(driver,monkeypatch):
 entry=write_owned_request(driver)
 responses=driver.task/'fleet/responses';responses.mkdir(parents=True)
 rid='cleanup-cancel-'+entry['request_id'][-49:]
 (responses/(rid+'.json')).write_text(json.dumps({'cancelled':True,'job_exists':True}))
 live={'state.json':{'status':'exited'},'resources':{'wrapper_alive':False,'service_alive':True,'identity_mismatch':False,'owned_group_alive':True}}
 dead={'state.json':{'status':'exited'},'resources':{'wrapper_alive':False,'service_alive':False,'identity_mismatch':False,'owned_group_alive':False}}
 sequence=iter([live,dead]);calls=[]
 monkeypatch.setattr(driver,'_fresh_cleanup_status',lambda e:calls.append(e['job']) or next(sequence))
 monkeypatch.setattr(M.R,'fleet_submit',lambda *a,**k:None)
 monkeypatch.setattr(M.time,'sleep',lambda seconds:None)
 result=driver._cleanup({'old':entry})
 assert len(calls)==2 and result['_status']['all_jobs_exited']


def test_cancelled_pending_request_does_not_need_a_created_job(driver,monkeypatch):
 entry=write_owned_request(driver);responses=driver.task/'fleet/responses';responses.mkdir(parents=True)
 rid='cleanup-cancel-'+entry['request_id'][-49:]
 (responses/(rid+'.json')).write_text(json.dumps({'cancelled':True,'pending_cancelled':True,'job_exists':False,
     'host':entry['host'],'job':entry['job'],'original_request_id':entry['request_id']}))
 monkeypatch.setattr(M.R,'fleet_submit',lambda *a,**k:None)
 monkeypatch.setattr(driver,'_fresh_cleanup_status',lambda e:pytest.fail('uncreated cancelled job queried'))
 result=driver._cleanup({'old':entry})
 assert result[entry['request_id']]['pending_cancelled']


def test_failure_cleanup_includes_untracked_old_request(driver,monkeypatch):
 stale=write_owned_request(driver);seen=[]
 monkeypatch.setattr(driver,'_cleanup',lambda entries:seen.extend(e['request_id'] for e in entries.values()))
 driver.on_failure({},RuntimeError('fixture'))
 assert stale['request_id'] in seen

def test_continue_waits_through_status_file_not_found_until_job_exists(driver,monkeypatch):
 i=driver.intent('producer',candidate(driver,'producer',3))
 intent_path=driver.task/'AUTONOMOUS_EVALUATOR_INTENT.json';intent_path.write_text(json.dumps(i))
 requests=driver.task/'fleet/requests';responses=driver.task/'fleet/responses'
 requests.mkdir(parents=True);responses.mkdir(parents=True)
 requests.joinpath(i['request_id']+'.json').write_text(json.dumps({k:i[k] for k in ('request_id','host','job','script','devices','args')}))
 responses.joinpath(i['request_id']+'.json').write_text(json.dumps({'submitted':True}))
 failed={'status':'failed','response':{'error':{'detail':'FileNotFound: job not created'}},
         'job_outcome':{'execution':'broker_failed'},'response_path':'status.json'}
 done={'status':'received','response':{'state.json':{'status':'exited','exit':0}},
       'job_outcome':{'execution':'succeeded'},'response_path':'status.json'}
 sequence=iter([failed,done]);monkeypatch.setattr(M.R,'fleet_job_status',lambda *a,**k:next(sequence))
 monkeypatch.setattr(M.C,'_complete_file',lambda *a,**k:True)
 monkeypatch.setattr(driver,'_cleanup',lambda *a,**k:None)
 monkeypatch.setattr(M.time,'sleep',lambda seconds:None)
 result=driver.continue_after_start({}, {})
 assert result['status']=='completed' and result['exit']==0

def test_continue_raises_exact_permanent_run_response(driver,monkeypatch):
 i=driver.intent('producer',candidate(driver,'producer',3))
 intent_path=driver.task/'AUTONOMOUS_EVALUATOR_INTENT.json';intent_path.write_text(json.dumps(i))
 requests=driver.task/'fleet/requests';responses=driver.task/'fleet/responses'
 requests.mkdir(parents=True);responses.mkdir(parents=True)
 requests.joinpath(i['request_id']+'.json').write_text(json.dumps({k:i[k] for k in ('request_id','host','job','script','devices','args')}))
 detail='control project does not match the published tracked snapshot: cross_host_case.py'
 responses.joinpath(i['request_id']+'.json').write_text(json.dumps({'error':'RuntimeError','detail':detail}))
 monkeypatch.setattr(M.R,'fleet_job_status',lambda *a,**k:pytest.fail('permanent run response must stop before status'))
 monkeypatch.setattr(driver,'_cleanup',lambda *a,**k:None)
 with pytest.raises(RuntimeError,match='published tracked snapshot') as caught:
  driver.continue_after_start({}, {})
 assert 'RuntimeError' in str(caught.value) and detail in str(caught.value)


def test_opt_in_external_finalizer_receives_identity_bound_cleanup(driver,monkeypatch):
 driver.settings['finalize_mode']='finalize'
 experiment=driver.project/'runs/current/experiment'
 experiment.mkdir(parents=True)
 entries={'producer':{'request_id':'producer-rid','host':driver.hosts['producer'],'job':'producer-job'},
          'consumer':{'request_id':'consumer-rid','host':driver.hosts['consumer'],'job':'consumer-job'}}
 evidence={'producer':{'experiment':str(experiment)},'consumer':{'experiment':str(experiment)}}
 intent={'request_id':'eval-rid','host':driver.hosts['producer'],'job':'eval-job'}
 cleanup={'producer':{'verified':True},'consumer':{'verified':True},
          '_status':{'all_jobs_exited':True}}
 requests=driver.task/'fleet/requests';responses=driver.task/'fleet/responses'
 requests.mkdir(parents=True);responses.mkdir(parents=True)
 submitted=[]
 monkeypatch.setattr(M.R,'fleet_submit',lambda *args,**kwargs:submitted.append(args))
 response={'state.json':{'status':'exited','exit':0},
           'result.json':{'status':'ACCEPTANCE_REFRESHED','acceptance_refreshed':True,
                          'model_started':False}}
 observed={'response':response,'response_path':'finalizer-status.json'}
 def observe(*args,**kwargs):
  response['result.json'].update(experiment=str(experiment),request_id=submitted[0][2])
  return observed
 monkeypatch.setattr(M.R,'fleet_job_status',observe)
 monkeypatch.setattr(M.C,'_complete_file',lambda *args,**kwargs:True)
 result=driver._run_external_finalizer(entries,evidence,intent,
                                       {'exit':0,'response_path':'eval-status.json'},cleanup)
 assert result['status']=='completed' and result['result']['acceptance_refreshed'] is True
 assert len(submitted)==1
 payload=json.loads(submitted[0][-1][0])
 assert payload['mode']=='finalize' and payload['experiment']==str(experiment)
 assert payload['cleanup_receipt']['_status']==cleanup['_status']
 assert all(payload['cleanup_receipt'][r]['verified'] for r in entries)
 assert payload['evaluator_receipt']['response_path']=='eval-status.json'


def test_external_finalizer_is_disabled_by_default(driver,monkeypatch):
 result=driver._run_external_finalizer({}, {}, {}, {}, {})
 assert result=={'status':'not_configured','model_started':False}


def test_successful_evaluator_reaches_cleanup_without_timeout(driver,monkeypatch):
 intent={'request_id':'eval-final','host':driver.hosts['producer'],'job':'eval-final',
         'script':driver.script,'devices':[],'args':[]}
 (driver.task/'AUTONOMOUS_EVALUATOR_INTENT.json').write_text(json.dumps(intent))
 monkeypatch.setattr(driver,'_check_request',lambda value: {'submitted':True})
 response={'state.json':{'status':'exited','exit':0},'result.json':{'protocol_pass':True}}
 monkeypatch.setattr(M.R,'fleet_job_status',lambda *a,**k:{'response':response,'response_path':'eval-proof'})
 monkeypatch.setattr(M.C,'_complete_file',lambda *a,**k:True)
 cleanup={'_status':{'all_jobs_exited':True}}
 monkeypatch.setattr(driver,'_cleanup',lambda entries:cleanup)
 result=driver.continue_after_start({}, {})
 assert result['exit']==0 and result['cleanup']==cleanup
 assert result['finalization']['status']=='not_configured'


def test_finalizer_rejects_unfinished_cleanup_before_submission(driver,monkeypatch):
 driver.settings['finalize_mode']='finalize'
 evidence={'producer':{'experiment':str(driver.project/'models/pangu/experiments/case')}}
 monkeypatch.setattr(M.R,'fleet_submit',lambda *a,**k:pytest.fail('submitted before cleanup'))
 with pytest.raises(RuntimeError,match='completed role cleanup'):
  driver._run_external_finalizer({},evidence,{}, {},{'_status':{'all_jobs_exited':False}})


def test_finalizer_accepts_registered_remote_model_experiment_root(driver,monkeypatch):
 driver.settings.update(finalize_mode='finalize',finalize_project_root='/remote/personal/vllm')
 evidence={'producer':{'experiment':'/remote/personal/other/models/pangu/experiments/case'}}
 with pytest.raises(RuntimeError,match='escapes its registered project'):
  driver._run_external_finalizer({},evidence,{}, {},{'_status':{'all_jobs_exited':True}})


def test_formal_model_adapter_stages_same_thin_entry(driver):
 source=driver.project/'models/pangu/adapters/pd_entry.py';source.parent.mkdir(parents=True)
 source.write_text('from fullnet.pd_adapter import main\nraise SystemExit(main())\n')
 config=driver.task/'PD_DRIVER_CONFIG.json';value=json.loads(config.read_text())
 value['role_adapter']='models/pangu/adapters/pd_entry.py';value.pop('role_script')
 config.write_text(json.dumps(value))
 current=M.Driver(driver.project,driver.task)
 assert current.script=='repair/model_role.py'
 assert (driver.task/current.script).read_bytes()==source.read_bytes()
 # Reopening adopts the same wrapper; changed code cannot overwrite this task.
 M.Driver(driver.project,driver.task)
 source.write_text('raise SystemExit(1)')
 with pytest.raises(RuntimeError,match='staged adapter differs'):
  M.Driver(driver.project,driver.task)
