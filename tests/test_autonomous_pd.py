import errno
import importlib.util
import json
from pathlib import Path
import pytest

s=importlib.util.spec_from_file_location('autonomous_pd',Path(__file__).resolve().parents[1]/'scripts/ops/autonomous_pd.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


class Driver:
    def __init__(self):self.scans=0;self.submits=[];self.pending={};self.confirm_ok=True;self.started=True;self.continued=False
    def scan(self,roles):
        self.scans+=1
        return {} if self.scans==1 else {r:{'device':self.scans} for r in roles}
    def confirm(self,first,roles):return first if self.confirm_ok else None
    def intent(self,r,c):return {'request_id':r+'-stable','job':r+'-stable'}
    def adopt(self,r,i):return self.pending.get(r)
    def submit(self,r,c,i):self.submits.append(r);self.pending[r]=i;return i
    def observe(self,r,e):return {'pid':12,'job_identity_matches':True,'model_log':'role.log','model_started':self.started}
    def continue_after_start(self,entries,evidence):
        self.continued=True
        return {'status':'running','pid':13,'identity':'ordinary-evaluation-worker'}


def queue(tmp_path,d,deadline=8):
    now=[0]
    return m.Queue(tmp_path,'case',['producer','consumer'],d,poll=1,deadline=deadline,
                   clock=lambda:now[0],sleep=lambda x:now.__setitem__(0,now[0]+x))


def test_window_does_not_exit_before_submit_and_models(tmp_path):
    d=Driver();q=queue(tmp_path,d);assert q.run()==0
    assert d.submits==['producer','consumer'] and d.continued


def test_confirmation_race_returns_to_wait(tmp_path):
    d=Driver();d.confirm_ok=False;q=queue(tmp_path,d)
    with pytest.raises(TimeoutError):q.run()
    assert d.submits==[] and q.state['status']=='FAILED'


def test_submitted_not_model_started(tmp_path):
    d=Driver();d.started=False;q=queue(tmp_path,d)
    with pytest.raises(TimeoutError):q.run()
    assert d.submits==['producer','consumer'] and not d.continued


def test_restart_adopts_saved_request(tmp_path):
    d=Driver();q=queue(tmp_path,d);intent=d.intent('producer',{})
    q.state['intents']['producer']=intent;d.pending['producer']=intent;q.update('SUBMITTING')
    q=queue(tmp_path,d);q.run();assert d.submits==['consumer']


def test_partial_submission_only_scans_missing_role(tmp_path):
    d=Driver();q=queue(tmp_path,d);q.state['entries']['producer']={'job':'already'};q.update('OBSERVING')
    q.run();assert d.submits==['consumer']


def test_broker_error_keeps_first_error_nonzero(tmp_path):
    d=Driver();d.scan=lambda _:(_ for _ in ()).throw(ConnectionError('stale broker'))
    q=queue(tmp_path,d)
    with pytest.raises(ConnectionError):q.run()
    assert q.state['error']=='stale broker'


def test_failure_cleans_partial_roles_and_preserves_first_error(tmp_path):
    d=Driver();seen=[]
    d.on_failure=lambda entries,error: seen.append((dict(entries),str(error))) or {'status':'cleaned'}
    d.observe=lambda r,e:{'failed':True,'error':'model load failed'}
    q=queue(tmp_path,d)
    with pytest.raises(RuntimeError,match='model load failed'):q.run()
    assert set(seen[0][0])=={'producer','consumer'}
    assert q.state['cleanup']['status']=='cleaned'


def test_cleanup_error_does_not_hide_original_failure(tmp_path):
    d=Driver();d.scan=lambda _:(_ for _ in ()).throw(ConnectionError('offline'))
    d.on_failure=lambda *args:(_ for _ in ()).throw(RuntimeError('cleanup unreachable'))
    q=queue(tmp_path,d)
    with pytest.raises(ConnectionError,match='offline'):q.run()
    assert q.state['error']=='offline' and q.state['cleanup_error']=='cleanup unreachable'


def test_interrupt_cleans_owned_partial_roles(tmp_path):
    d=Driver();seen=[]
    d.observe=lambda *args:(_ for _ in ()).throw(KeyboardInterrupt())
    d.on_failure=lambda entries,error:seen.append(set(entries)) or {'status':'cleaned'}
    q=queue(tmp_path,d)
    with pytest.raises(KeyboardInterrupt):q.run()
    assert seen==[{'producer','consumer'}] and q.state['error_type']=='KeyboardInterrupt'


def test_missing_process_identity_cannot_count_as_start(tmp_path):
    d=Driver();d.observe=lambda r,e:{'model_started':True}
    with pytest.raises(TimeoutError):queue(tmp_path,d).run()


def test_no_ai_handoff_without_durable_continuation(tmp_path):
    d=Driver();d.continue_after_start=lambda *args:None
    with pytest.raises(RuntimeError,match='durable'):queue(tmp_path,d).run()


def test_resource_race_requeues_only_with_bound_cleanup(tmp_path):
    d=Driver();original=d.submit;attempt=[0]
    def submit(role,choice,intent):
        attempt[0]+=1
        if attempt[0]==1:
            raise m.ResourceWindowChanged({'request_id':intent['request_id'],'model_started':False,
                                           'cleanup_verified':True,'pending_request':False})
        return original(role,choice,intent)
    d.submit=submit;q=queue(tmp_path,d);q.run()
    assert len(q.state['resource_requeues'])==1 and d.continued


def test_resource_race_without_cleanup_stops(tmp_path):
    d=Driver();d.submit=lambda *args:(_ for _ in ()).throw(m.ResourceWindowChanged({}))
    with pytest.raises(RuntimeError,match='cleanup'):queue(tmp_path,d).run()


def test_recover_lock_waits_then_records_acquired(tmp_path):
    now=[0];sleeps=[];calls=[0]
    def clock():return now[0]
    def sleep(seconds):sleeps.append(seconds);now[0]+=seconds
    def acquire():
        calls[0]+=1
        if calls[0]<=2:raise BlockingIOError('busy')
        return 'lock'
    result=m.acquire_task_lock(tmp_path,True,acquire,clock=clock,sleep=sleep,timeout=900,interval=5)
    assert result=='lock' and calls[0]==3 and sleeps==[5,5]
    wait=json.loads((tmp_path/'AUTONOMOUS_PD_LOCK_WAIT.json').read_text())
    assert wait['status']=='acquired' and wait['attempts']==2 and wait['deadline']==900


def test_recover_lock_wait_times_out(tmp_path):
    now=[0];sleeps=[]
    def clock():return now[0]
    def sleep(seconds):sleeps.append(seconds);now[0]+=seconds
    def acquire():raise BlockingIOError('busy')
    with pytest.raises(TimeoutError,match='lock wait'):
        m.acquire_task_lock(tmp_path,True,acquire,clock=clock,sleep=sleep,timeout=10,interval=5)
    wait=json.loads((tmp_path/'AUTONOMOUS_PD_LOCK_WAIT.json').read_text())
    assert wait['status']=='timed_out' and wait['attempts']==3 and sleeps==[5,5]


def test_non_lock_error_is_not_retried_and_nonrecover_is_immediate(tmp_path):
    error=OSError(errno.EBADF,'bad lock')
    with pytest.raises(OSError,match='bad lock'):
        m.acquire_task_lock(tmp_path,True,lambda:(_ for _ in ()).throw(error),
                           clock=lambda:0,sleep=lambda _:pytest.fail('slept'))
    with pytest.raises(BlockingIOError,match='busy'):
        m.acquire_task_lock(tmp_path,False,lambda:(_ for _ in ()).throw(BlockingIOError('busy')),
                           clock=lambda:0,sleep=lambda _:pytest.fail('slept'))
    assert not (tmp_path/'AUTONOMOUS_PD_LOCK_WAIT.json').exists()


@pytest.mark.parametrize('resource_race', [False, True])
def test_real_cli_runs_complete_cpu_fixture_without_ai(tmp_path, resource_race):
    import subprocess,sys,json
    project=tmp_path/'project';task=project/'runs/cpu-fixture';task.mkdir(parents=True)
    driver=task/'driver.py'
    source='''
import os,sys
sys.path.insert(0, PROJECT_ROOT)
from scripts.ops.autonomous_pd import ResourceWindowChanged
class Driver:
 def __init__(self,project,task): self.n=0; self.task=task; self.rejected=False
 def scan(self,roles):
  self.n+=1
  return {} if self.n==1 else {r:{'device':0} for r in roles}
 def confirm(self,first,roles): return first
 def intent(self,r,c): return {'request_id':r,'job':r}
 def adopt(self,r,i): return None
 def submit(self,r,c,i):
  if RESOURCE_RACE and not self.rejected:
   self.rejected=True
   raise ResourceWindowChanged({'request_id':i['request_id'],'model_started':False,
       'cleanup_verified':True,'pending_request':False})
  return i
 def observe(self,r,e):
  return {'pid':os.getpid(),'job_identity_matches':True,'model_log':'CPU_FIXTURE_ONLY','model_started':True}
 def continue_after_start(self,entries,evidence):
  path=self.task/'CPU_ONLY_COMPLETE';path.write_text('fixture: no device or model')
  return {'status':'completed','exit':0,'evidence':str(path)}
'''
    source=source.replace('PROJECT_ROOT',repr(str(Path(__file__).resolve().parents[1])))
    driver.write_text(source.replace('RESOURCE_RACE',repr(resource_race)))
    script=Path(__file__).resolve().parents[1]/'scripts/ops/autonomous_pd.py'
    result=subprocess.run([sys.executable,'-B',str(script),'--project',str(project),'--task',str(task),
                           '--driver',str(driver),'--identity','cpu-fixture','--poll-seconds','1','--deadline-seconds','8'],
                          capture_output=True,text=True,timeout=12)
    assert result.returncode==0,result.stderr
    assert json.loads((task/'AUTONOMOUS_PD_STATE.json').read_text())['status']=='COMPLETED'
    assert (task/'CPU_ONLY_COMPLETE').is_file()
