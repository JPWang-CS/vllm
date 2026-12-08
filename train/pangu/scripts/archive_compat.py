"""Repack a result ZIP with explicit DOS-compatible directory entries and short paths."""
import argparse, json, re, zipfile
from pathlib import Path, PurePosixPath

def profile_map(name):
    parts=name.split('/')
    # Only directory components identify a profiler rank.  Filenames such as
    # ``rank_0_iter_0.jsonl`` must remain under their original top-level
    # namespace (profile/ vs precision/) rather than collapsing to profile/rank0.
    rank_i=next((i for i,p in enumerate(parts[:-1]) if re.match(r'rank_\d+_',p)),None)
    if rank_i is None:return None
    rank=re.match(r'rank_(\d+)_',parts[rank_i]).group(1)
    tail=parts[rank_i+1:]
    if 'ASCEND_PROFILER_OUTPUT' in tail:
        j=tail.index('ASCEND_PROFILER_OUTPUT')
        return '/'.join(['profile',f'rank{rank}','export']+tail[j+1:])
    if tail and (tail[0].startswith('PROF_') or tail[0].startswith('PROF')):
        return '/'.join(['profile',f'rank{rank}','raw']+tail)
    if not tail:
        return '/'.join(['profile',f'rank{rank}',Path(name).name])
    return '/'.join(['profile',f'rank{rank}']+tail)

def remap(name):
    mapped=profile_map(name)
    return mapped or name

def repack(source, output, map_path, readme_path, replacement_entry=None, replacement_file=None):
    source,output=Path(source),Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    entries=[]; used=set(); long_map={}; next_short=1
    with zipfile.ZipFile(source) as zin:
        infos=[x for x in zin.infolist() if not x.is_dir()]
        for info in infos:
            original=info.filename.replace('\\','/').lstrip('./'); target=remap(original)
            if len(target)>180:
                while f'profile/long/{next_short}/{Path(target).name}' in used: next_short+=1
                short=f'profile/long/{next_short}/{Path(target).name}'; next_short+=1; long_map[target]=short; target=short
            if target in used:
                base,suffix=Path(target).stem,Path(target).suffix; n=2; candidate=f'{target}-{n}{suffix}'
                while candidate in used:n+=1;candidate=f'{base}-{n}{suffix}'
                target=candidate
            used.add(target); entries.append((original,target,zin.read(info)))
    if replacement_entry and replacement_file:
        replacement_data=Path(replacement_file).read_bytes(); replaced=False
        for i,(original,target,data) in enumerate(entries):
            if target==replacement_entry or original==replacement_entry:
                entries[i]=(original,target,replacement_data);replaced=True;break
        if not replaced:
            entries.append((replacement_entry,replacement_entry,replacement_data));used.add(replacement_entry)
    path_map={original:target for original,target,_ in entries}
    map_bytes=json.dumps({'source':str(source),'entries':path_map,'long_paths':long_map,'original_file_count':len(entries)},ensure_ascii=False,indent=2).encode()
    readme=("# Windows 兼容结果包\n\n本包由原始训练结果 ZIP 重新封装，原始文件逐字节保留。\n"
            "写入了显式目录条目，目录/文件使用 DOS 兼容属性；profile 原始深路径映射到 `profile/rankR/export/`、`profile/rankR/raw/`，避免 Windows Shell 解压器静默跳过。\n"
            "`archive-path-map.json` 保存原路径到兼容路径的完整映射。新增说明和映射文件不属于原始训练文件。\n").encode()
    dirs=set()
    for _,target,_ in entries:
        p=PurePosixPath(target).parent
        while str(p) not in ('','.'): dirs.add(str(p)+'/');p=p.parent
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as zout:
        for d in sorted(dirs):
            z=zipfile.ZipInfo(d);z.create_system=0;z.external_attr=0x10;z.compress_type=zipfile.ZIP_STORED;zout.writestr(z,b'')
        for _,target,data in entries:
            z=zipfile.ZipInfo(target);z.create_system=0;z.external_attr=0x20;z.compress_type=zipfile.ZIP_DEFLATED;zout.writestr(z,data)
        for target,data in (('archive-path-map.json',map_bytes),('README-windows-compat.md',readme)):
            z=zipfile.ZipInfo(target);z.create_system=0;z.external_attr=0x20;z.compress_type=zipfile.ZIP_DEFLATED;zout.writestr(z,data)
    with zipfile.ZipFile(output) as check:
        if check.testzip(): raise ValueError('repacked archive CRC failure')
        if any(i.create_system!=0 for i in check.infolist()): raise ValueError('non-DOS entry present')
    Path(map_path).write_bytes(map_bytes);Path(readme_path).write_bytes(readme)
    return {'status':'PASS','input':str(source),'output':str(output),'original_files':len(entries),'output_entries':len(dirs)+len(entries)+2,'max_path':max(map(len,used),default=0),'map':str(map_path)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--map',required=True);p.add_argument('--readme',required=True);p.add_argument('--replace-entry');p.add_argument('--replace-file');a=p.parse_args();print(json.dumps(repack(a.input,a.output,a.map,a.readme,a.replace_entry,a.replace_file),ensure_ascii=False))
if __name__=='__main__':main()
