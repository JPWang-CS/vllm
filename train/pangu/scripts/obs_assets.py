"""Download OBS assets through the installed Huawei OBS SDK only.

Credentials are read once from a private FIFO/file or an approved environment
adapter, never printed or persisted. This command does not run shell commands
or training; it downloads one object into the task directory.
"""
import argparse, json, logging, os, stat, tempfile
from pathlib import Path
from urllib.parse import urlparse


def parse_uri(uri):
    p=urlparse(uri)
    if p.scheme!='obs' or not p.netloc or not p.path.strip('/'): raise ValueError('uri must be obs://bucket/key')
    return p.netloc,p.path.lstrip('/')


def credentials(path):
    p=Path(path)
    if p.exists() and os.name!='nt':
        mode=stat.S_IMODE(p.stat().st_mode)
        if mode & 0o077: raise ValueError('credentials FIFO/file must not be group/world accessible')
    raw=p.read_text(encoding='utf-8')
    try: value=json.loads(raw)
    finally:
        try: p.unlink()
        except FileNotFoundError: pass
    required=('ak','sk','endpoint')
    if not all(isinstance(value.get(k),str) and value[k] for k in required): raise ValueError('credentials JSON must contain non-empty ak, sk, endpoint')
    value['token']=value.get('token','') or ''
    return value


def download(uri, output, credential_path, expected_size=None, receipt=None):
    bucket,key=parse_uri(uri); cred=credentials(credential_path); output=Path(output).resolve()
    if output.exists(): raise FileExistsError(f'output exists: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    logging.getLogger('obs').setLevel(logging.CRITICAL); logging.getLogger('obs_sdk').setLevel(logging.CRITICAL)
    try:
        from obs import ObsClient
    except ImportError as exc: raise RuntimeError('Huawei OBS SDK is not installed in the selected environment') from exc
    client=ObsClient(access_key_id=cred['ak'],secret_access_key=cred['sk'],security_token=cred['token'],server=cred['endpoint'])
    tmp=output.with_name(output.name+'.part')
    if tmp.exists(): raise FileExistsError(f'temporary output exists: {tmp}')
    try:
        response=client.getObject(bucket,key,downloadPath=str(tmp))
        status=getattr(response,'status',None)
        if status not in (200,201): raise RuntimeError(f'OBS download failed with status {status}')
        size=tmp.stat().st_size
        if expected_size is not None and size!=expected_size: raise RuntimeError(f'OBS size mismatch: {size} != {expected_size}')
        tmp.replace(output)
        result={'status':'DOWNLOADED','uri':uri,'output':str(output),'bytes':size,'expected_size':expected_size}
        if receipt: Path(receipt).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    finally:
        try: client.close()
        except Exception: pass
        if tmp.exists(): tmp.unlink()


def download_bundle(spec_path, credential_path, receipt=None):
    spec=json.loads(Path(spec_path).read_text(encoding='utf-8'))
    items=spec.get('objects',spec) if isinstance(spec,(dict,list)) else None
    if not isinstance(items,list) or not items: raise ValueError('bundle spec must contain a non-empty objects list')
    cred=credentials(credential_path)
    try:
        from obs import ObsClient
    except ImportError as exc: raise RuntimeError('Huawei OBS SDK is not installed in the selected environment') from exc
    logging.getLogger('obs').setLevel(logging.CRITICAL); logging.getLogger('obs_sdk').setLevel(logging.CRITICAL)
    client=ObsClient(access_key_id=cred['ak'],secret_access_key=cred['sk'],security_token=cred['token'],server=cred['endpoint']); results=[]
    try:
        for item in items:
            if not isinstance(item,dict): raise ValueError('bundle objects must be JSON objects')
            bucket,key=parse_uri(item['uri']); out=Path(item['output']).resolve()
            if out.exists(): raise FileExistsError(f'output exists: {out}')
            out.parent.mkdir(parents=True,exist_ok=True); tmp=out.with_name(out.name+'.part')
            if tmp.exists(): raise FileExistsError(f'temporary output exists: {tmp}')
            try:
                response=client.getObject(bucket,key,downloadPath=str(tmp)); status=getattr(response,'status',None)
                if status not in (200,201): raise RuntimeError(f'OBS download failed with status {status}')
                size=tmp.stat().st_size; expected=item.get('expected_size')
                if expected is not None and size!=int(expected): raise RuntimeError(f'OBS size mismatch: {size} != {expected}')
                tmp.replace(out); results.append({'status':'DOWNLOADED','uri':item['uri'],'output':str(out),'bytes':size,'expected_size':expected})
            finally:
                if tmp.exists(): tmp.unlink()
    finally:
        try: client.close()
        except Exception: pass
    result={'status':'DOWNLOADED','objects':results}
    if receipt: Path(receipt).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True); d=sub.add_parser('download'); d.add_argument('--uri',required=True); d.add_argument('--output',required=True); d.add_argument('--credentials-fifo',required=True); d.add_argument('--expected-size',type=int); d.add_argument('--receipt'); b=sub.add_parser('download-bundle'); b.add_argument('--spec',required=True); b.add_argument('--credentials-fifo',required=True); b.add_argument('--receipt')
    args=p.parse_args()
    if args.command=='download': print(json.dumps(download(args.uri,args.output,args.credentials_fifo,args.expected_size,args.receipt),ensure_ascii=False))
    if args.command=='download-bundle': print(json.dumps(download_bundle(args.spec,args.credentials_fifo,args.receipt),ensure_ascii=False))


if __name__=='__main__': main()
