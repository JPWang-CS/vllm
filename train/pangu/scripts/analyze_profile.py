"""Build a rank-local profile summary and a small interval timeline HTML."""
import argparse, csv, json, re
from decimal import Decimal
from pathlib import Path

CORES={"AI_CORE","AI_VECTOR_CORE","MIX_AIC","MIX_AIV"}
def d(v):
    try:return Decimal(str(v).strip().replace(',',''))
    except Exception:return None
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def field(r,*names):
    for n in names:
        if n in r:return r[n]
    return None
def events(obj):
    if isinstance(obj,list):return obj
    return obj.get('traceEvents',[]) if isinstance(obj,dict) else []
def lane(r):
    core=str(field(r,'Accelerator Core','Core') or '').upper(); typ=str(field(r,'Type','Name') or '')
    if typ=='HcclLaunchAicpuKernel':return 'launch'
    if core=='COMMUNICATION':return 'communication'
    if core in CORES:return 'compute'
    return 'other'
def union(xs):
    out=[]
    for a,b in sorted(xs):
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out
def subtract(base,cuts):
    cuts=union(cuts);out=[]
    for a,b in base:
        cur=a
        for c,d in cuts:
            if d<=cur:continue
            if c>=b:break
            if c>cur:out.append([cur,min(c,b)])
            cur=max(cur,d)
            if cur>=b:break
        if cur<b:out.append([cur,b])
    return out
def intersect(a,b): return union([[max(x,c),min(y,d)] for x,y in a for c,d in b if max(x,c)<min(y,d)])
def find_ranks(raw):
    out={}
    for p in raw.rglob('profiler_info_*.json'):
        try:r=json.loads(p.read_text(encoding='utf-8-sig')).get('rank_id')
        except Exception:continue
        folder=p.parent/'ASCEND_PROFILER_OUTPUT'
        if folder.joinpath('kernel_details.csv').exists():out[int(r)]=folder
    return dict(sorted(out.items()))
def parse(rank,folder):
    rs=rows(folder/'kernel_details.csv'); starts=[d(field(r,'Start Time(us)','Start Time')) for r in rs]; origin=next(x for x in starts if x is not None)
    es=[]; ids=set()
    for r in rs:
        st,du=d(field(r,'Start Time(us)','Start Time')),d(field(r,'Duration(us)','Duration')); sid=field(r,'Step Id','StepID','Step')
        if st is None or du is None or sid is None:continue
        sid=str(sid).strip()
        if not sid: continue
        ids.add(sid);es.append({'step':sid,'start_us':float(st-origin),'duration_us':float(du),'lane':lane(r),'name':field(r,'Name','Type') or 'unknown','stream':field(r,'Stream ID','Stream') or ''})
    trace=[]
    for p in folder.glob('trace_view.json'):
        try:trace=events(json.loads(p.read_text(encoding='utf-8-sig')))
        except Exception:pass
    windows={}
    for e in trace:
        m=re.search(r'ProfilerStep[#:_-]?(\d+)',str(e.get('name','')),re.I); ts,dur=d(e.get('ts')),d(e.get('dur'))
        if m and ts is not None and dur is not None:windows[m.group(1)]=[float(ts-origin),float(ts+dur-origin)]
    steps={}
    for sid in sorted(ids,key=lambda x:(not x.isdigit(),int(x) if x.isdigit() else x)):
        by={k:union([[e['start_us'],e['start_us']+e['duration_us']] for e in es if e['step']==sid and e['lane']==k]) for k in ('compute','communication','launch','other')}
        win=windows.get(sid); c,comm=by['compute'],by['communication']; cc=union(c+comm)
        cpu=[{'name':str(e.get('name','')),'ts':float(d(e.get('ts'))-origin),'dur':float(d(e.get('dur')) or 0)} for e in trace if e.get('name') and str(e.get('cat','')).lower() in ('cpu_op','user_annotation') and not re.search(r'ProfilerStep',str(e.get('name')),re.I) and d(e.get('ts')) is not None and d(e.get('dur')) is not None and d(e.get('dur'))>1000 and win and float(d(e.get('ts'))-origin)>=win[0] and float(d(e.get('ts'))-origin)<=win[1]]
        total=(win[1]-win[0]) if win else None
        steps[sid]={'window_us':win,'lanes':by,'events':[e for e in es if e['step']==sid],'cpu_events':cpu,'compute_only_us':subtract(c,comm),'communication_only_us':subtract(comm,c),'overlap_us':intersect(c,comm),'free_us':subtract([win],cc) if win else [],'metrics_ms':{'step':float(total/1000) if total is not None else None,'compute':float(sum(b-a for a,b in c)/1000),'communication_only':float(sum(b-a for a,b in subtract(comm,c))/1000),'overlap':float(sum(b-a for a,b in intersect(c,comm))/1000),'free':float(sum(b-a for a,b in subtract([win],cc))/1000) if win else None}}
    return {'rank':rank,'step_ids':sorted(ids),'steps':steps,'clock':'rank-local'}
def html(summary):
    root=Path(__file__).resolve().parents[1]
    template=(root/'templates/profile-timeline.html').read_text(encoding='utf-8-sig')
    viewer=(root/'assets/profile-viewer.js').read_text(encoding='utf-8-sig')
    data=json.dumps(summary,ensure_ascii=False).replace('</','<\\/')
    return template.replace('__DATA__',data).replace('__VIEWER__',viewer)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw-root',required=True);p.add_argument('--summary-output',required=True);p.add_argument('--timeline-html');p.add_argument('--expected-ranks',default='');a=p.parse_args();raw=Path(a.raw_root).resolve();dirs=find_ranks(raw);expected=sorted(int(x) for x in a.expected_ranks.replace(',',' ').split()) if a.expected_ranks.strip() else sorted(dirs);summary={'status':'incomplete','rank_ids':sorted(dirs),'expected_rank_ids':expected,'ranks':[parse(k,v) for k,v in dirs.items()],'shared_clock_verified':False,'cross_rank_order_claim':False};step_sets=[set(x['step_ids']) for x in summary['ranks']];common=set.intersection(*step_sets) if step_sets else set();summary['common_step_ids']=sorted(common,key=lambda x:(not x.isdigit(),int(x) if x.isdigit() else x));summary['status']='collected' if sorted(dirs)==expected and summary['common_step_ids'] and all(summary['ranks'][i]['steps'][sid]['window_us'] is not None for i in range(len(summary['ranks'])) for sid in summary['common_step_ids']) else 'incomplete';Path(a.summary_output).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');
    if a.timeline_html:Path(a.timeline_html).write_text(html(summary),encoding='utf-8')
    print(json.dumps({'status':summary['status'],'rank_ids':summary['rank_ids'],'output':a.summary_output},ensure_ascii=False))
    if summary['status']!='collected': raise SystemExit(1)
if __name__=='__main__':main()
