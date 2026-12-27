"""Actual fleet adapter. No AI calls; all requests have stable saved identities."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import re
import sys
import time

# Import the exact public exception, including when its CLI runs as __main__.
for candidate in Path(__file__).resolve().parents:
    if (candidate / "scripts/ops/cross_host_case.py").is_file():
        sys.path.insert(0, str(candidate));sys.path.insert(0, str(candidate / "src"));break
from scripts.ops import cross_host_case as C
from scripts.ops import recover_framework as R
from scripts.ops.autonomous_pd import ResourceWindowChanged
from fullnet.deployment_preparation import validate_pd_port_plan




def decoded(response):
    value=copy.deepcopy(response)
    for name,meta in value.get("file_metadata",{}).items():
        if isinstance(meta,dict) and meta.get("json_valid") is True and not meta.get("truncated"):
            if isinstance(value.get(name),str):value[name]=json.loads(value[name])
    return value


def response_error_text(response):
    """Keep the broker error class and detail together, with a hard bound."""
    if not isinstance(response,dict):return str(response)[:1200]
    value=response
    if isinstance(response.get("error"),dict):value=response["error"]
    parts=[str(value.get(k)) for k in ("error","detail") if isinstance(value,dict) and value.get(k)]
    if not parts and response.get("error") is not None:parts=[str(response["error"])]
    return ": ".join(parts)[:1200] or str(response)[:1200]


def mapping(text):
    result={}
    for board,slot,chip,phy,name in re.findall(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s*$",text,re.M):
        if "mcu" not in name.lower():result[int(board)]=int(phy)
    return result


class Driver:
    def __init__(self,project,task):
        self.project=Path(project).resolve(strict=True);self.task=Path(task).resolve(strict=True)
        self.case=C.CrossHostCase(self.project,self.task,self.task/"repair/CROSS_HOST_CASE.json")
        self.hosts={r:v["host"] for r,v in self.case.spec["roles"].items()}
        self.settings=C._read_json(C._task_input(self.task,self.task/'PD_DRIVER_CONFIG.json','PD_DRIVER_CONFIG.json'))
        probe_ports=self.settings.get('role_payload',{}).get('preflight_ports')
        if probe_ports is not None:
            validate_pd_port_plan(self.settings.get('ports',{}),probe_ports)
        adapter=self.settings.get('role_adapter')
        if adapter is not None:
            source=(self.project/adapter).resolve(strict=True)
            if (not source.is_relative_to(self.project/'models') or source.parent.name!='adapters'
                    or source.suffix!='.py' or source.stat().st_size>65536):
                raise ValueError('role_adapter must be a model adapter inside this project')
            self.script='repair/model_role.py'
            destination=self.task/self.script
            if not destination.resolve().is_relative_to(self.task):
                raise ValueError('staged adapter escapes this task through a link')
            destination.parent.mkdir(exist_ok=True)
            content=source.read_bytes()
            if destination.exists():
                if destination.resolve().parent!=self.task/'repair' or destination.read_bytes()!=content:
                    raise RuntimeError('staged adapter differs; retain this task and prepare a new one')
            else:
                with destination.open('xb') as stream:stream.write(content)
        else:
            self.script=self.settings['role_script']
        C._task_input(self.task,self.task/self.script,self.script)
        self.prepares=self.settings['prepares']
        if set(self.prepares)!=set(self.hosts):raise ValueError('prepare roles differ from case')
        self.excluded_devices=self._validate_excluded_devices(self.settings.get('excluded_devices',{}))
        expected=self.settings.get('expected_samples')
        if type(expected) is not int or expected<=0:raise ValueError('expected_samples must be a positive integer')
        self.prefix=self.case.spec['case_id'][:24]
        self._last_intent_ns = -1
        self.prepared={};self.first={};self.last={};self.observed={};self.frozen_inputs=None
        self.cleanup_queries={}
        self.status_requests={}
        self.status_cache={}
        self.cleaned_requests=set()

    @staticmethod
    def _validate_excluded_devices(value):
        if value is None:
            return {}
        if not isinstance(value,dict):
            raise ValueError('excluded_devices must be a mapping of host to board id lists')
        result={}
        for host,boards in value.items():
            if not isinstance(host,str) or not host.strip():
                raise ValueError('excluded_devices host must be a non-empty string')
            if not isinstance(boards,list):
                raise ValueError('excluded_devices values must be lists of board ids')
            normalized=[]
            for board in boards:
                if type(board) is not int or board<0:
                    raise ValueError('excluded_devices board ids must be non-negative integers')
                if board not in normalized:
                    normalized.append(board)
            result[host]=normalized
        return result

    def owned_requests(self):
        """Find this case's durable run requests, including ones absent from state."""
        found={}
        for path in sorted((self.task/'fleet/requests').glob('*.json')):
            value=C._read_json(path)
            if value.get('action')!='run' or value.get('script')!=self.script:continue
            args=value.get('args',[])
            try:payload=json.loads(args[0]) if len(args)==1 else None
            except (ValueError,TypeError):continue
            if not isinstance(payload,dict) or payload.get('case_id')!=self.case.spec['case_id']:continue
            role=payload.get('mode')
            if role not in ('producer','consumer','front'):continue
            if not isinstance(value.get('host'),str) or not value.get('host'):
                raise RuntimeError('owned case request has no bound host')
            found[value['request_id']]={**value,'role':role,'request_path':str(path)}
        return found

    def prepare_attempt(self,entries,intents):
        keep={e['request_id'] for e in [*entries.values(),*intents.values()] if e.get('request_id')}
        stale={rid:e for rid,e in self.owned_requests().items() if rid not in keep and rid not in self.cleaned_requests}
        if stale:self._cleanup(stale)
        return {'stale_requests_checked':len(stale),'retained_requests':sorted(keep)}

    def reset_failed_attempt(self):
        path=self.task/'repair'/('CROSS_HOST_STATE.before-recovery-'+str(time.time_ns())+'.json')
        C._write_json_atomic(path,self.case.state)
        archive_suffix='before-recovery-'+str(time.time_ns())
        for name in ('AUTONOMOUS_EVALUATOR_INTENT.json','AUTONOMOUS_EVALUATOR_STATE.json'):
            source=self.task/name
            if source.is_file():
                archive=self.task/(source.stem+'.'+archive_suffix+source.suffix)
                source.replace(archive)
        self.case.state.update(entries=[],status='WAITING')
        self.case.state.pop('selection',None)
        C._write_json_atomic(self.task/'repair/CROSS_HOST_STATE.json',self.case.state)

    def _fresh_cleanup_status(self,entry):
        key=(entry['host'],entry['job'])
        rid=self.cleanup_queries.get(key)
        if rid is None:
            rid='cleanup-status-'+str(time.time_ns());self.cleanup_queries[key]=rid
            R.fleet_submit(self.project,self.task,rid,'status',entry['host'],entry['job'],devices=[],args=[])
        path=self.task/'fleet/responses'/(rid+'.json')
        if not path.is_file():return None
        self.cleanup_queries.pop(key,None)
        value=decoded(C._read_json(path))
        if value.get('error'):raise RuntimeError('cleanup status failed: '+str(value['error']))
        return value

    def _status_cache_update(self,key,result):
        if result.get('status')=='pending':return
        response=decoded(result.get('response') or {})
        state=response.get('state.json',{}) if isinstance(response,dict) else {}
        successful=(result.get('status')=='received' and not result.get('error')
                    and isinstance(state,dict) and state.get('status')=='running')
        if successful:self.status_cache[key]=copy.deepcopy(result)
        else:self.status_cache.pop(key,None)

    def _status(self,role,job,wait=0):
        host=self.hosts[role];key=(host,job)
        request_id=self.status_requests.get(key)
        if request_id is not None:
            result=R.fleet_status(self.project,self.task,request_id,wait_seconds=wait)
            if result.get('status')!='pending':self.status_requests.pop(key,None)
            self._status_cache_update(key,result)
            if result.get('status')=='pending' and key in self.status_cache:
                return copy.deepcopy(self.status_cache[key])
            return result
        result=R.fleet_job_status(self.project,self.task,host,job,wait_seconds=wait)
        if result.get('status')=='pending' and result.get('request_id'):
            self.status_requests[key]=result['request_id']
        elif result.get('status')!='pending':
            self.status_requests.pop(key,None)
        self._status_cache_update(key,result)
        if result.get('status')=='pending' and key in self.status_cache:
            return copy.deepcopy(self.status_cache[key])
        return result

    def _prepare(self,role):
        if role in self.prepared:return self.prepared[role]
        job=self.prepares[role]
        observed=self._status(role,job,15)
        raw=observed.get("response")
        if not isinstance(raw,dict) or not observed.get("response_path"):return None
        response=decoded(raw)
        if Path(str(response.get("job",""))).name!=job:return None
        original=C._read_json(self.task/"fleet/requests"/(job+".json"))
        if original.get("host")!=self.hosts[role] or original.get("job")!=job:raise ValueError("prepare request identity mismatch")
        prepared={"response_path":observed["response_path"],"response":response,
                  "_request_binding":{"host":original["host"],"job":job,"request_id":original["request_id"]}}
        proof_candidate={"host":self.hosts[role],"prepare_request_id":job,"prepare_job":job}
        ok,proof=C._cpu_prepare_proof({"cpu_prepare":prepared},proof_candidate)
        if not ok:
            state=response.get("state.json",{})
            if state.get("status")=="exited":raise RuntimeError("CPU prepare rejected: "+str(proof))
            return None
        self.prepared[role]=prepared
        return prepared

    def _inventory(self,roles):
        req=self.case.inventory_requests();by_host={}
        wanted={self.hosts[r] for r in roles};end=time.time()+150
        pending={v["host"]:v["request_id"] for v in req["requests"] if v["host"] in wanted}
        while time.time()<end and len(by_host)<len(wanted):
            for host,rid in pending.items():
                if host in by_host:continue
                path=self.task/"fleet/responses"/(rid+".json")
                if not path.is_file():continue
                raw=C._read_json(path)
                if raw.get("error"):continue
                if not C._fresh_stamp(raw,time.time(),150):continue
                by_host[host]=raw
            if len(by_host)<len(wanted):time.sleep(3)
        return by_host

    def _candidates(self,roles,inventory):
        spec=copy.deepcopy(self.case.spec);spec["candidates"]=[];payload={}
        rejected={}
        for role in roles:
            host=self.hosts[role];raw=inventory.get(host)
            prepared=self._prepare(role)
            if not isinstance(raw,dict) or not prepared:continue
            container=raw.get("container_query",{});mp=container.get("mapping",{})
            if mp.get("exit")!=0:continue
            identities=mapping(mp.get("stdout",""))
            payload[host]={**raw,"cpu_prepare":prepared}
            base=next(v for v in self.case.spec["candidates"] if v["role"]==role and v["host"]==host)
            for board,physical in identities.items():
                if board in self.excluded_devices.get(host,[]):
                    rejected.setdefault(role,[]).append({
                        "host":host,"device_ids":[board],"board_id":board,
                        "physical_id":physical,
                        "reason":"explicitly excluded by settings.excluded_devices"})
                    continue
                spec["candidates"].append({**base,"device_ids":[board],"board_id":board,
                    "physical_id":physical,"runtime_device":board,
                    "runtime_mapping_status":"must_be_verified_by_role_ACL_before_launch",
                    "prepare_request_id":self.prepares[role],"prepare_job":self.prepares[role]})
        result=C.eligible_candidates(spec,payload,now=time.time(),ttl=150)
        for role,items in rejected.items():
            result.setdefault("rejected",{}).setdefault(role,[]).extend(items)
        return result

    def scan(self,roles):
        # Required CPU input preparation precedes the freshness-sensitive
        # device window, never delays submission after that window opens.
        if self.frozen_inputs is None:self.frozen_inputs=self._evaluation_inputs()
        raw=self._inventory(roles);eligible=self._candidates(roles,raw)
        self.first=eligible
        C._write_json_atomic(self.task/"repair/QUEUE_FIRST_SCAN.json",eligible)
        return {r:sorted(eligible.get("candidates",{}).get(r,[]),key=lambda v:v["board_id"])[0]
                for r in roles if eligible.get("candidates",{}).get(r)}

    def confirm(self,first,roles):
        raw=self._inventory(roles);eligible=self._candidates(roles,raw)
        C._write_json_atomic(self.task/"repair/QUEUE_SECOND_SCAN.json",eligible)
        def defer(reason):
            C._write_json_atomic(self.task/'repair/QUEUE_CONFIRM_DEFERRED.json',{'at':time.time(),'reason':reason,'first':first,'second':eligible})
            return None
        selected={};first_selected={};second_selected={}
        for role in roles:
            originals=self.first.get('candidates',{}).get(role,[]) or ([first[role]] if role in first else [])
            pairs=[(a,b) for a in originals if time.time()-a['inventory_at']<=150
                   for b in eligible.get('candidates',{}).get(role,[]) if C._candidate_key(a)==C._candidate_key(b)]
            if not pairs:return defer("no common healthy idle device in confirmation: "+role)
            a,match=min(pairs,key=lambda pair:pair[0]['board_id'])
            first_selected[role]=[a];second_selected[role]=[match];selected[role]=match
        # Already submitted roles are retained by identity; their busy cards
        # are never scanned as if they were missing roles.
        prior=self.case.state.get("selection",{}).get("selected",{})
        for role in self.case.spec["roles"]:
            if role not in roles:
                if role not in prior:raise RuntimeError("partial submit has no original selection")
                first_selected[role]=[prior[role]];second_selected[role]=[prior[role]]
        self.case.record_selection({"candidates":first_selected},{"candidates":second_selected})
        C._write_json_atomic(self.task/"repair/QUEUE_SECOND_SCAN.json",eligible)
        self.last=selected
        return selected

    def intent(self,role,choice):
        # Persisted by the public queue before any request is written.
        # Two intents in one scheduler tick must not share a request file.
        self._last_intent_ns = max(time.time_ns(), self._last_intent_ns + 1)
        identity=self.prefix+"-"+role+"-"+str(self._last_intent_ns)
        payload={**self.settings.get("role_payload",{}),"mode":role,"role":role,"host":choice["host"],
            "peer_host":self.hosts["consumer" if role=="producer" else "producer"],
            "producer_host":self.hosts["producer"],"consumer_host":self.hosts["consumer"],
            "board_id":choice["board_id"],"physical_id":choice["physical_id"],
            "runtime_device":choice["runtime_device"],"request_id":identity,
            "case_id":self.case.spec["case_id"],"expected_samples":self.settings['expected_samples']}
        ports=self.settings.get('ports',{})
        if ports:
            payload['service_ports']=dict(ports)
            names=('producer','producer_kv','log_mirror') if role=='producer' else ('consumer','consumer_kv','log_mirror')
            payload['_fullnet_ports']={name:ports[name] for name in names}
            probe_ports=payload.get('preflight_ports')
            if probe_ports:
                validate_pd_port_plan(ports,probe_ports)
                payload['_fullnet_ports']['probe_kv']=probe_ports[role+'_kv']
                if role=='producer':payload['_fullnet_ports']['probe_http']=probe_ports['http']
        if role=='producer':
            if self.frozen_inputs is None:raise RuntimeError('frozen input gate must precede the device scan')
            payload['frozen_inputs']=self.frozen_inputs
            payload['producer_runtime']=choice['runtime_device']
            payload['selected_devices']={r:{k:v[k] for k in ('host','board_id','physical_id','runtime_device')}
                                         for r,v in self.case.state.get('selection',{}).get('selected',{}).items()}
        return {"role":role,"host":choice["host"],"request_id":identity,"job":identity,
                "script":self.script,"devices":choice["device_ids"],"args":[json.dumps(payload)],"choice":choice}

    def _check_request(self,intent):
        path=self.task/"fleet/requests"/(intent["request_id"]+".json")
        if not path.is_file():return None
        request=C._read_json(path)
        for key in ("host","job","script","devices","args"):
            if request.get(key)!=intent[key]:raise RuntimeError("existing request differs: "+key)
        return request

    def adopt(self,role,intent):
        if self._check_request(intent) is None:return None
        # An unanswered original request is still owned work. Re-adopt it;
        # do not wait for its card to become idle or submit another request.
        receipt=self.case.submit_role(role,**{k:intent[k] for k in ("host","job","request_id","script","devices","args")})
        return {**intent,"receipt":receipt,"adopted":True}

    def submit(self,role,choice,intent):
        if C._candidate_key(choice)!=C._candidate_key(intent["choice"]):
            raise RuntimeError("saved intent selection changed; inspect original before replay")
        receipt=self.case.submit_role(role,**{k:intent[k] for k in ("host","job","request_id","script","devices","args")})
        return {**intent,"receipt":receipt}

    def observe(self,role,entry):
        accepted=self.task/'fleet/responses'/(entry['request_id']+'.json')
        if not accepted.is_file():
            return {'model_started':False,'job_identity_matches':False,
                    'observation':'original request pending; no status query for an uncreated job'}
        run_receipt=C._read_json(accepted)
        if run_receipt.get('error'):
            return {'failed':True,'error':str(run_receipt),'model_started':False}
        if run_receipt.get('submitted') is not True:
            return {'model_started':False,'job_identity_matches':False,
                    'observation':'waiting for bound remote job creation'}
        observed=self._status(role,entry["job"])
        response=decoded(observed.get("response") or {})
        state=response.get("state.json",{});validation=response.get("validation.json",{})
        if not isinstance(state,dict):state={}
        if not isinstance(validation,dict):validation={}
        proof={"host":entry["host"],"job":entry["job"],"request_id":entry["request_id"],
               "observation":observed.get("observation"),"model_started":False,"job_identity_matches":False,
               "remote_job_root":response.get("job"),"snapshot_at":response.get("broker_checked_at")}
        self.observed[role]=response
        if state.get("status")=="exited":
            return {**proof,"failed":True,"error":str(response.get("failure.json") or response.get("result.json") or state)}
        if observed.get("job_outcome",{}).get("execution")=="failed":
            return {**proof,"failed":True,"error":str(response.get("failure.json") or observed.get("job_outcome"))}
        if not C._fresh_stamp(response,time.time(),180):return proof
        facts=validation.get("load_facts",{})
        identity=(Path(str(response.get("job",""))).name==entry["job"]
            and all(validation.get(k)==v for k,v in {"host":entry["host"],"job":entry["job"],
                "request_id":entry["request_id"],"role":role,"case_id":self.case.spec["case_id"]}.items()))
        lines=facts.get("load_lines",[]) if isinstance(facts,dict) else []
        pid=validation.get("pid")
        started=(identity and state.get("status")=="running" and type(pid) is int and pid>0
                 and validation.get("model_started") is True and facts.get("weights_loaded") is True
                 and isinstance(lines,list) and bool(lines))
        proof.update(pid=pid,job_identity_matches=identity,model_started=started,
            model_log=str(response.get("job",""))+"/logs/pd-split-"+role+".log" if lines else None,
            load_lines=lines,validation_path=observed.get("response_path"),mapping=validation.get("mapping"))
        for name in ('experiment','preflight_receipt'):
            if isinstance(validation.get(name),str):proof[name]=validation[name]
        return proof

    def _cleanup(self,entries):
        results={};entries={e['request_id']:e for e in entries.values() if e['request_id'] not in self.cleaned_requests}
        for rid0,entry in entries.items():
            self._check_request(entry)
            rid="cleanup-cancel-"+entry["request_id"][-49:]
            path=self.task/"fleet/requests"/(rid+".json")
            if not path.exists():R.fleet_submit(self.project,self.task,rid,"cancel",entry["host"],entry["job"],devices=[],args=[])
            else:
                old=C._read_json(path)
                if old.get('host')!=entry['host'] or old.get('job')!=entry['job']:
                    raise RuntimeError('cleanup request identity differs')
            results[rid0]={"cancel_request":rid,"job":entry["job"],"host":entry["host"],"verified":False}
        end=time.time()+self.settings.get('cleanup_timeout_seconds',900)
        while time.time()<end:
            done=True
            for rid0,entry in entries.items():
                item=results[rid0]
                if item['verified']:continue
                cancel_path=self.task/'fleet/responses'/(item['cancel_request']+'.json')
                if not cancel_path.is_file():done=False;continue
                cancel=decoded(C._read_json(cancel_path))
                if cancel.get('error'):raise RuntimeError('cancel failed: '+str(cancel['error']))
                if (cancel.get('cancelled') is True and cancel.get('pending_cancelled') is True
                        and cancel.get('job_exists') is False):
                    if (cancel.get('host')!=entry['host'] or cancel.get('job')!=entry['job']
                            or cancel.get('original_request_id')!=entry['request_id']):
                        raise RuntimeError('pending cancellation identity mismatch')
                    item.update(verified=True,pending_cancelled=True,cancel_response=str(cancel_path));continue
                response=self._fresh_cleanup_status(entry)
                if response is None:done=False;continue
                state=response.get("state.json",{})
                resources=response.get('resources',{})
                item['verified']=(isinstance(state,dict) and state.get('status')=='exited'
                    and resources.get('wrapper_alive') is False and resources.get('service_alive') is False
                    and resources.get('owned_group_alive') is False
                    and resources.get('identity_mismatch') is False)
                if not item['verified']:done=False
                item.update(state=state,resources=resources)
                item["post_device_records"]={k:v for k,v in response.items() if re.fullmatch(r"device-\d+-post.txt",k)}
            C._write_json_atomic(self.task/'AUTONOMOUS_ROLE_CLEANUP.json',results)
            if done:break
            time.sleep(self.settings.get('cleanup_poll_seconds',10))
        results['_status']={'all_jobs_exited':done,'checked_at':time.time()}
        C._write_json_atomic(self.task/"AUTONOMOUS_ROLE_CLEANUP.json",results)
        if not done:raise RuntimeError('own role cleanup incomplete; inspect AUTONOMOUS_ROLE_CLEANUP.json')
        self.cleaned_requests.update(entries)
        return results

    def on_failure(self,entries,error):
        # Include exact durable case entries when submit returned after writing
        # the request but before the public queue saved its receipt.
        known=dict(entries)
        for entry in self.case.state.get("entries",[]):
            if entry.get("script")==self.script and entry.get("role") in self.hosts:known.setdefault(entry["role"],entry)
        for rid,entry in self.owned_requests().items():known[rid]=entry
        return self._cleanup(known)

    def _evaluation_inputs(self):
        job=self.settings['input_prepare_job'];end=time.time()+300
        while time.time()<end:
            observed=R.fleet_job_status(self.project,self.task,self.hosts['producer'],job,wait_seconds=5)
            response=decoded(observed.get('response') or {})
            state=response.get('state.json',{});result=response.get('result.json',{})
            if isinstance(state,dict) and state.get('status')=='exited':
                if state.get('exit')!=0 or not C._complete_file(response,'result.json','json'):
                    raise RuntimeError('frozen inputs job failed: '+str(response))
                if result.get('status')!='INPUTS_PREPARED' or result.get('samples')!=self.settings['expected_samples']:
                    raise RuntimeError('frozen input contract mismatch')
                if Path(str(response.get('job',''))).name!=job:raise RuntimeError('input job mismatch')
                directory=Path(result['input_root'])
                return {'dataset':str(directory/'all.jsonl'),
                        'constants':str(directory/'constants.py'),
                        'evaluation_contract':str(directory/'evaluation.original.json')}
            time.sleep(5)
        raise TimeoutError('frozen inputs not ready')

    def _run_external_finalizer(self, entries, evidence, intent, evaluator, cleanup):
        """Run an opt-in no-model finalizer after the control queue cleanup.

        The finalizer owns the experiment-side receipt and calls the existing
        acceptance API.  The driver only submits a stable, identity-bound
        request and never changes acceptance.json itself.
        """
        if self.settings.get('finalize_mode') != 'finalize':
            return {'status': 'not_configured', 'model_started': False}
        experiments = {str(value['experiment'])
                       for value in evidence.values()
                       if isinstance(value, dict) and value.get('experiment')}
        if len(experiments) != 1:
            raise RuntimeError('finalizer needs one shared experiment path from both roles')
        experiment = next(iter(experiments))
        remote_root = str(self.settings.get('finalize_project_root', self.project)).replace('\\', '/').rstrip('/')
        normalized = experiment.replace('\\', '/')
        if not normalized.startswith(remote_root + '/') or '..' in normalized.split('/'):
            raise RuntimeError('finalizer experiment escapes its registered project')
        if cleanup.get('_status', {}).get('all_jobs_exited') is not True:
            raise RuntimeError('finalizer requires completed role cleanup')
        request_path = self.task / 'AUTONOMOUS_FINALIZE_INTENT.json'
        script = self.settings.get('finalize_script', self.script)
        if request_path.is_file():
            final_intent = C._read_json(request_path)
            if final_intent.get('action') != 'run' or final_intent.get('script') != script:
                raise RuntimeError('existing finalizer intent identity differs')
            saved = json.loads(final_intent['args'][0])
            if saved.get('experiment') != experiment or saved.get('case_id') != self.case.spec['case_id']:
                raise RuntimeError('existing finalizer experiment identity differs')
        else:
            request_id = self.prefix + '-finalize-' + str(time.time_ns())
            host = self.settings.get('finalize_host', self.hosts['producer'])
            job = self.settings.get('finalize_job', request_id)
            evaluator_receipt = {
                'request_id': intent.get('request_id'), 'host': intent.get('host'),
                'job': intent.get('job'), 'response_path': evaluator.get('response_path'),
                'exit': evaluator.get('exit'),
            }
            payload = {
                'mode': self.settings.get('finalize_mode'),
                'case_id': self.case.spec['case_id'],
                'request_id': request_id,
                'experiment': experiment,
                'evaluator_receipt': evaluator_receipt,
                'cleanup_receipt_path': str(self.task / 'AUTONOMOUS_ROLE_CLEANUP.json'),
                'cleanup_receipt': {k: ({**{field: value.get(field) for field in
                    ('verified', 'job', 'host', 'resources')},
                    'state': {field: value.get('state', {}).get(field) for field in ('status', 'exit')}} if k != '_status' else value)
                    for k, value in cleanup.items()},
                'entries': {role: {key: value.get(key) for key in ('request_id', 'host', 'job', 'devices')}
                            for role, value in entries.items()},
                'service_ports': self.settings.get('ports', {}),
                'runtime': copy.deepcopy(self.settings.get('role_payload', {}).get('runtime', {})),
                'model_started': False,
                'no_model_started': True,
            }
            argument = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
            if len(argument) > 4096:
                raise RuntimeError('finalizer payload exceeds the bounded argument contract')
            final_intent = {
                'request_id': request_id, 'action': 'run', 'host': host, 'job': job,
                'script': script, 'devices': [], 'args': [argument],
            }
            C._write_json_atomic(request_path, final_intent)
        request_file = self.task / 'fleet/requests' / (final_intent['request_id'] + '.json')
        if request_file.is_file():
            self._check_request(final_intent)
        else:
            R.fleet_submit(self.project, self.task, final_intent['request_id'], 'run',
                           final_intent['host'], final_intent['job'], final_intent['script'],
                           [], final_intent['args'])
        deadline = time.time() + float(self.settings.get('finalize_timeout_seconds', 900))
        while time.time() < deadline:
            response_file = self.task / 'fleet/responses' / (final_intent['request_id'] + '.json')
            if response_file.is_file():
                submitted = C._read_json(response_file)
                if submitted.get('error'):
                    raise RuntimeError('finalizer run rejected: ' + response_error_text(submitted))
            observed = R.fleet_job_status(self.project, self.task, final_intent['host'],
                                          final_intent['job'], wait_seconds=5)
            response = decoded(observed.get('response') or {})
            state = response.get('state.json', {})
            if isinstance(state, dict) and state.get('status') == 'exited':
                if state.get('exit') != 0 or not C._complete_file(response, 'result.json', 'json'):
                    raise RuntimeError('finalizer failed: ' + str(response.get('failure.json') or response.get('result.json')))
                result = response.get('result.json') or {}
                if (result.get('acceptance_refreshed') is not True
                        or result.get('model_started') is not False
                        or result.get('experiment') != experiment
                        or result.get('request_id') != final_intent['request_id']):
                    raise RuntimeError('finalizer did not prove acceptance refresh without model start')
                final = {'status': 'completed', 'exit': 0,
                        'evidence': observed.get('response_path'), 'result': result}
                C._write_json_atomic(self.task / 'AUTONOMOUS_FINALIZE_STATE.json', final)
                return final
            if observed.get('job_outcome', {}).get('execution') == 'failed':
                raise RuntimeError('finalizer execution failed: ' + str(observed))
            time.sleep(5)
        raise TimeoutError('external acceptance finalizer deadline reached')

    def continue_after_start(self,entries,evidence):
        path=self.task/"AUTONOMOUS_EVALUATOR_INTENT.json"
        if path.exists():intent=C._read_json(path)
        else:
            rid=self.prefix+"-eval-"+str(time.time_ns())
            compact_entries={r:{k:e[k] for k in ('host','job','request_id','devices')}
                             for r,e in entries.items()}
            compact_evidence={r:{k:e[k] for k in ('host','job','request_id','pid','remote_job_root',
                                                 'model_log','experiment','preflight_receipt') if k in e}
                              for r,e in evidence.items()}
            payload={**copy.deepcopy(self.settings.get('role_payload',{})),
                "mode":"front","case_id":self.case.spec["case_id"],"request_id":rid,
                "expected_samples":self.settings['expected_samples'],
                "producer_host":self.hosts["producer"],"consumer_host":self.hosts["consumer"],
                "roles":compact_entries,"model_evidence":compact_evidence,"cleanup_owner":"control_queue",
                "producer_request_id":entries['producer']['request_id'],
                "consumer_request_id":entries['consumer']['request_id'],
                "producer_runtime":evidence['producer'].get('mapping',{}).get('acl',{}).get('runtime_device', entries['producer']['choice']['runtime_device']),
                "frozen_inputs":self._evaluation_inputs()}
            if self.settings.get('ports'):
                payload['service_ports']=dict(self.settings['ports'])
                payload['_fullnet_ports']={k:self.settings['ports'][k] for k in ('proxy','front')}
            argument=json.dumps(payload,ensure_ascii=False,separators=(',',':'))
            if len(argument)>4096:raise ValueError('evaluator payload exceeds the fleet argument contract')
            intent={"host":self.hosts["producer"],"job":rid,"request_id":rid,"script":self.script,
                    "devices":[],"args":[argument]}
            C._write_json_atomic(path,intent)
        if self._check_request(intent) is None:
            R.fleet_submit(self.project,self.task,intent["request_id"],"run",intent["host"],intent["job"],self.script,[],intent["args"])
        end=time.time()+self.settings.get("evaluation_deadline_seconds",8*3600)
        continuation = None
        evaluator_observed = None
        try:
            while time.time()<end:
                # A run receipt is the authoritative submission decision.  A
                # status query may transiently report FileNotFound while the
                # broker has not created the job; only a failed run response
                # is a permanent submission failure.
                run_path=self.task/"fleet/responses"/(intent["request_id"]+".json")
                if run_path.is_file():
                    run_response=C._read_json(run_path)
                    if run_response.get("error"):
                        raise RuntimeError("evaluator run rejected: "+response_error_text(run_response))
                    if run_response.get("submitted") is not True:
                        raise RuntimeError("evaluator run response is not accepted: "+str(run_response))
                observed=R.fleet_job_status(self.project,self.task,intent["host"],intent["job"],wait_seconds=5)
                evaluator_observed = observed
                response=decoded(observed.get("response") or {})
                state=response.get("state.json",{})
                C._write_json_atomic(self.task/"AUTONOMOUS_EVALUATOR_STATE.json",observed)
                if isinstance(state,dict) and state.get("status")=="exited":
                    if state.get("exit")!=0:raise RuntimeError("evaluator failed: "+str(response.get("failure.json") or response.get("result.json")))
                    if not C._complete_file(response,'result.json','json'):
                        raise RuntimeError('evaluator exited without complete actual result.json')
                    continuation = {"status":"completed","exit":0,
                                    "evidence":observed["response_path"]}
                    break
                execution=observed.get("job_outcome",{}).get("execution")
                if execution=="broker_failed":
                    # Do not turn a status-side missing-job observation into
                    # a permanent failure; the run response check above is
                    # the deciding gate.
                    if run_path.is_file():
                        accepted=C._read_json(run_path)
                        if accepted.get("error"):
                            raise RuntimeError("evaluator run rejected: "+response_error_text(accepted))
                elif execution=="failed":
                    raise RuntimeError("evaluator rejected: "+str(observed))
                time.sleep(20)
            else:
                raise TimeoutError("evaluator deadline reached")
        finally:
            cleanup = self._cleanup(entries)
            if continuation is not None:
                evaluator = {'exit': continuation['exit'],
                             'response_path': evaluator_observed.get('response_path')
                             if isinstance(evaluator_observed, dict) else None}
                continuation['cleanup'] = cleanup
                continuation['finalization'] = self._run_external_finalizer(
                    entries, evidence, intent, evaluator, cleanup)
        return continuation
