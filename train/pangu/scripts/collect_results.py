"""Collect a finished PanGu pipeline run locally, without storage/network services."""
import argparse
import csv
import json
import os
import re
import shutil
import stat
import tarfile
from pathlib import Path


STAGES = ('smoke20', 'precision', 'profile', 'verify', 'cleanup')
RESERVED = {'logs', 'precision', 'profile', 'smoke', 'config', 'runtime', 'artifacts',
            'environment', 'framework', 'attempts', 'cache', 'tmp', 'checkpoints', 'data'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def safe(root, path):
    """Reject links, special files and paths outside the declared run."""
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('source outside run: ' + str(path))
    for item in [path, *path.parents]:
        if item == root.parent:
            break
        if item.is_symlink() or getattr(item, 'is_junction', lambda: False)():
            raise ValueError('linked input is not allowed: ' + str(item))
    if path.exists():
        info = path.stat()
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            raise ValueError('special input is not allowed: ' + str(path))
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise ValueError('hard-linked input is not allowed: ' + str(path))
    return resolved


def ended(root, finalizer=False):
    state = load(safe(root, 'runtime/state.json'))
    lock = root / 'runtime/run.lock'
    if finalizer:
        owner = load(safe(root, lock))
        if owner.get('pid') != os.getpid() or state.get('status') != 'RUNNING' or state.get('active_stage') != 'archive':
            raise ValueError('finalizer must be the owning pipeline archive process')
        if any(state.get('stages', {}).get(s, {}).get('status') != 'PASS' for s in STAGES):
            raise ValueError('finalizer requires completed training, precision, profile, verify and cleanup')
        cleanup = load(safe(root, 'artifacts/cleanup.json'))
        if cleanup.get('status') != 'PASS' or cleanup.get('state') != 'exited':
            raise ValueError('finalizer requires a stopped task container')
    else:
        if lock.exists():
            raise ValueError('run.lock exists; refuse to collect an active or unclosed run')
        if state.get('status') not in ('PASS', 'FAIL'):
            raise ValueError('run is not terminal')
        exit_file = safe(root, 'runtime/driver.exit')
        if not exit_file.is_file():
            raise ValueError('driver.exit is missing; run closure is not established')
        code = exit_file.read_text().strip()
        if not re.fullmatch(r'\d+', code) or (state['status'] == 'PASS' and code != '0'):
            raise ValueError('driver exit contradicts terminal state')
    return state


class Collector:
    def __init__(self, root, output, state):
        self.root, self.output, self.state = root, output, state
        self.files, self.issues, self.ranks = [], [], []

    def issue(self, text):
        if text not in self.issues:
            self.issues.append(text)

    def file(self, source, target=None, required=True):
        source = safe(self.root, source)
        rel = source.relative_to(self.root).as_posix()
        if not source.is_file() or source.stat().st_size == 0:
            if required:
                self.issue('missing or empty: ' + rel)
            if not source.is_file():
                return
        target = Path(target or rel)
        if target.is_absolute() or '..' in target.parts:
            raise ValueError('invalid output member')
        dest = self.output / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        before = source.stat()
        shutil.copyfile(source, dest)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('source changed while collecting: ' + rel)
        self.files.append({'source': rel, 'path': target.as_posix(), 'bytes': dest.stat().st_size})

    def tree(self, path, target=None):
        path = safe(self.root, path)
        if not path.is_dir():
            self.issue('missing directory: ' + str(path.relative_to(self.root)))
            return
        for item in sorted(path.rglob('*')):
            safe(self.root, item)
            if item.is_file():
                self.file(item, Path(target or path.relative_to(self.root)) / item.relative_to(path), required=False)

    def logs(self):
        for stage in ('smoke20', 'profile', 'precision', 'environment', 'deploy', 'cleanup'):
            folder = self.root / 'logs' / stage
            if not folder.is_dir():
                self.issue('missing stage logs: ' + stage)
                continue
            logs = sorted(folder.glob('*.log'))
            if not logs:
                self.issue('missing stage log: ' + stage)
            for log in logs:
                self.file(log, required=stage in ('smoke20', 'profile', 'precision'))
                self.file(log.with_suffix('.exit'))
                self.file(log.with_suffix('.result.json'))
                if stage in ('smoke20', 'profile'):
                    # Earlier retry attempts may not have a process-exit
                    # sidecar; validate it when present without requiring it.
                    self.file(log.with_suffix('.process.exit'), required=False)
            latest = self.state.get('stages', {}).get(stage, {})
            if stage in STAGES and latest.get('status') != 'PASS':
                self.issue('stage did not pass: ' + stage)
            if logs:
                suffixes = ['.exit']
                if stage in ('smoke20', 'profile') and logs[-1].with_suffix('.process.exit').is_file():
                    suffixes.append('.process.exit')
                for suffix in suffixes:
                    exit_file = safe(self.root, logs[-1].with_suffix(suffix))
                    if not exit_file.is_file() or exit_file.read_text().strip() != '0':
                        self.issue('latest stage exit is missing/nonzero: ' + stage + suffix)
                result_file = safe(self.root, logs[-1].with_suffix('.result.json'))
                if result_file.is_file() and load(result_file).get('status') != 'PASS':
                    self.issue('latest stage result is not PASS: ' + stage)
                if stage in ('smoke20', 'profile'):
                    mode = 'smoke' if stage == 'smoke20' else stage
                    config_file = self.root / 'config' / (mode + '.json')
                    count = load(safe(self.root, config_file)).get('train_steps', 0) if config_file.is_file() else 0
                    iterations = set()
                    with safe(self.root, logs[-1]).open(encoding='utf-8', errors='replace') as handle:
                        for line in handle:
                            iterations.update(int(x) for x in re.findall(r'\biteration\s+(\d+)\s*/', line))
                    if count <= 0 or iterations != set(range(1, count + 1)):
                        self.issue('training log iteration coverage mismatch: ' + stage)

    def configs(self):
        for name in ('train.before.yaml', 'train.after.yaml', 'smoke.json', 'profile.json', 'source-manifest.json'):
            self.file('config/' + name)
        source_manifest = self.root / 'config/source-manifest.json'
        if source_manifest.is_file():
            refs = load(safe(self.root, source_manifest))
            if set(refs) != {'model', 'train', 'accelerate'}:
                self.issue('source-manifest must name model/train/accelerate YAML')
            for path in refs.values():
                source = safe(self.root, path)
                if not source.is_relative_to(self.root / 'config/source'):
                    raise ValueError('source YAML must be a task snapshot under config/source')
                self.file(source)
        for mode in ('smoke', 'profile'):
            for name in ('effective-args.json', 'effective-check.json', 'preview.json', 'training.json', 'output/launch.sh'):
                self.file(mode + '/' + name, 'config/' + mode + '/' + name)

    def precision(self):
        self.file('precision/command.json')
        self.file('precision/acceptance.json')
        reports = list((self.root / 'precision/results').rglob('precision_report.json'))
        if len(reports) != 1:
            self.issue('expected exactly one official precision report')
        for report in reports:
            report = safe(self.root, report)
            self.file(report)
            self.file(report.with_suffix('.md'), required=False)
            value = load(report)
            req = value.get('requirement_2_self_align', {})
            configs = req.get('configs_tested', [])
            if req.get('status') != 'PASS' or not configs or any(x.get('status') != 'PASS' for x in configs):
                self.issue('official precision report is not PASS')
            logs = report.parent / 'logs'
            self.tree(logs)
            prefixes = {}
            for item in logs.glob('req2_*_run*.log'):
                m = re.fullmatch(r'(req2_.+)_run([12])\.log', item.name)
                if m and item.stat().st_size:
                    prefixes.setdefault(m[1], set()).add(m[2])
            if not prefixes or any(x != {'1', '2'} for x in prefixes.values()) or len(prefixes) != len(configs):
                self.issue('official precision run1/run2 logs are incomplete')

    def profile(self):
        self.file('profile/manifest.json', 'config/profile-manifest.json')
        self.file('artifacts/profile-verification.json', 'config/profile-verification.json')
        manifest_file = self.root / 'profile/manifest.json'
        if not manifest_file.is_file():
            return
        manifest = load(safe(self.root, manifest_file))
        records = manifest.get('ranks', [])
        config_path = self.root / 'config/profile.json'
        expected = load(safe(self.root, config_path)).get('profile_ranks', []) if config_path.is_file() else []
        observed = [int(r['global_rank']) for r in records]
        if not expected or sorted(observed) != sorted(expected) or len(observed) != len(set(observed)):
            self.issue('expected/observed ranks are missing or duplicated')
        verifier = self.root / 'artifacts/profile-verification.json'
        verified = load(safe(self.root, verifier)) if verifier.is_file() else {}
        if verified.get('status') != 'VERIFIED_PROFILE' or sorted(r['global_rank'] for r in verified.get('ranks', [])) != sorted(expected):
            self.issue('profile verifier evidence is incomplete')
        roots, names = [], set()
        for record in records:
            rank = int(record['global_rank'])
            meta_path = safe(self.root, record['metadata'])
            if not meta_path.is_file():
                self.issue('missing profiler metadata for rank ' + str(rank))
                continue
            meta = load(meta_path)
            if int(meta.get('rank_id', -1)) != rank:
                self.issue('profiler metadata rank mismatch: ' + str(rank))
            folder, rank_dir = meta_path.parent, meta_path.parent.parent
            match = re.match(r'^rank_(\d+)_', rank_dir.name)
            if not match or int(match[1]) != rank or rank_dir.name in names:
                raise ValueError('ambiguous original rank directory: ' + str(rank_dir))
            names.add(rank_dir.name)
            for rel in ('profiler_metadata.json', 'FRAMEWORK/torch.op_range', 'FRAMEWORK/torch.op_mark',
                        'FRAMEWORK/torch.memory_usage', 'ASCEND_PROFILER_OUTPUT/trace_view.json',
                        'ASCEND_PROFILER_OUTPUT/kernel_details.csv'):
                path = safe(self.root, folder / rel)
                if not path.is_file() or not path.stat().st_size:
                    self.issue('rank ' + str(rank) + ' missing or empty: ' + rel)
            for key, filename in (('trace', 'trace_view.json'), ('operator_csv', 'kernel_details.csv')):
                if safe(self.root, record[key]) != (folder / 'ASCEND_PROFILER_OUTPUT' / filename).resolve():
                    self.issue('rank ' + str(rank) + ' manifest export path mismatch')
            profs = [p for p in folder.glob('PROF_*') if p.is_dir()]
            has_host = len(profs) == 1 and any(p.is_file() and p.stat().st_size for p in (profs[0] / 'host/data').glob('*'))
            has_device = len(profs) == 1 and any(p.is_file() and p.stat().st_size for p in profs[0].glob('device_*/data/*'))
            if not has_host or not has_device:
                self.issue('rank ' + str(rank) + ' raw PROF host/device data is incomplete')
            steps, devices = set(), set()
            kernels = folder / 'ASCEND_PROFILER_OUTPUT/kernel_details.csv'
            if kernels.is_file():
                with kernels.open(encoding='utf-8-sig', newline='') as handle:
                    for row in csv.DictReader(handle):
                        if row.get('Step Id', '').strip():
                            steps.add(row['Step Id'].strip())
                        if row.get('Device_id', '').strip():
                            devices.add(row['Device_id'].strip())
            if str(record['device']) not in devices or not steps:
                self.issue('rank ' + str(rank) + ' kernel device/step coverage missing')
            proof = next((r for r in verified.get('ranks', []) if r['global_rank'] == rank), {})
            if steps != {str(x) for x in proof.get('step_ids', [])}:
                self.issue('rank ' + str(rank) + ' step IDs differ from verified capture')
            self.ranks.append({'rank': rank, 'device': record['device'], 'steps': sorted(steps),
                               'directory': rank_dir.name, 'schedule': meta.get('config', {}).get('common_config', {}).get('schedule', {})})
            roots.append(rank_dir)
        if not roots:
            self.issue('no original rank directories to archive')
            return
        with tarfile.open(self.output / 'profiling-original.tar.gz', 'w:gz') as archive:
            for folder in roots:
                for path in [folder, *sorted(folder.rglob('*'))]:
                    path = safe(self.root, path)
                    before = path.stat()
                    member = folder.name + ('/' + path.relative_to(folder).as_posix() if path != folder else '')
                    archive.add(path, arcname=member, recursive=False)
                    if path.is_file():
                        after = path.stat()
                        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                            raise ValueError('profile input changed during collection')
                        self.files.append({'source': path.relative_to(self.root).as_posix(),
                                           'path': 'profiling-original.tar.gz!/' + member, 'bytes': before.st_size})
        self.files.append({'source': None, 'path': 'profiling-original.tar.gz',
                           'bytes': (self.output / 'profiling-original.tar.gz').stat().st_size})

    def environment(self):
        path = self.root / 'artifacts/environment.json'
        self.file(path, 'config/environment-observed.json')
        observed = load(safe(self.root, path)) if path.is_file() else {}
        context = self.root / 'config/collection-context.json'
        self.file(context)
        declared = load(safe(self.root, context)) if context.is_file() else {}
        # Keep the context contract explicit while accepting the model-feature,
        # official-parallelism-difference and asset-reuse metadata introduced by
        # the 7BV6 recipe. Do not silently discard these fields: they are copied
        # into environment.yaml below for downstream acceptance.
        allowed = {'schema_version', 'recipe', 'image', 'model', 'parallel', 'source_root',
                   'features', 'official_parallel', 'assets'}
        if set(declared) - allowed:
            raise ValueError('unexpected fields in collection context')
        for key in ('torch', 'torch_npu', 'python', 'machine'):
            if not observed.get(key):
                self.issue('observed environment field missing: ' + key)
        # JSON is a YAML 1.2 subset; no third-party YAML dependency is needed.
        unavailable = []
        for key in ('cann', 'nnal', 'omni', 'driver'):
            value = observed.get(key)
            if not value or value == 'unavailable' or isinstance(value, dict) and value.get('version_status') == 'unavailable':
                unavailable.append(key)
        dump(self.output / 'environment.yaml', {'observed': observed, 'run': declared,
             'driver_and_device_evidence': 'logs/environment/',
             'unavailable': unavailable})
        return declared

    def run(self):
        self.logs()
        self.configs()
        self.precision()
        self.profile()
        context = self.environment()
        for name in ('cleanup.json', 'results-verified.json'):
            self.file('artifacts/' + name, 'config/' + name, required=name == 'cleanup.json')
        source_status = self.state.get('status')
        # A failed pipeline can still have a valid experiment payload when the
        # only failed stage is the pipeline's own archive step.  This is the
        # recovery path for an archive/schema incompatibility: all compute and
        # verification stages must have passed, and the terminal state remains
        # visible in the delivery metadata instead of being disguised as PASS.
        archive_only_failure = (
            source_status == 'FAIL'
            and self.state.get('active_stage') == 'archive'
            and all(self.state.get('stages', {}).get(stage, {}).get('status') == 'PASS'
                    for stage in STAGES)
        )
        if source_status == 'FAIL' and not archive_only_failure:
            self.issue('source experiment ended with FAIL')
        result = {'schema_version': 1, 'status': 'INCOMPLETE' if self.issues else 'COMPLETE',
                  'source_status': source_status, 'recipe': context.get('recipe', 'unavailable'),
                  'collection_mode': 'pipeline_finalizer' if self.state.get('_collection_finalizer') else 'finished_run',
                  'archive_recovery': archive_only_failure,
                  'ranks': self.ranks, 'issues': self.issues, 'files': self.files}
        lines = ['# PanGu 原始实验结果', '', '收集状态：' + result['status'],
                 '源任务状态：' + str(source_status), '配方：' + result['recipe'], '',
                 '- logs/：正式训练、采集训练、精度执行及环境日志和退出码。',
                 '- precision/：官方精度报告及对应原始运行日志。',
                 '- config/：原始 YAML、有效参数、启动命令和采集验证记录。',
                 '- environment.yaml：实际环境记录与镜像、模型、并行信息。',
                 '- profiling-original.tar.gz：各原始 rank 目录；trace_view.json 是可打开的流水数据。',
                 '- files.json：源路径、交付路径、字节数、缺项及采集 rank/step；清单不列自身。', '', '## 采样']
        lines += ['- rank ' + str(r['rank']) + ' / device ' + str(r['device']) + ' / 原始 step ' + ', '.join(r['steps']) for r in self.ranks]
        lines += ['', '## 缺项', *(['- ' + x for x in self.issues] or ['无。'])]
        (self.output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        for name in ('environment.yaml', 'README.md'):
            self.files.append({'source': None, 'path': name, 'bytes': (self.output / name).stat().st_size})
        dump(self.output / 'files.json', result)
        return result


def collect(run_root, output_dir, *, finalizer=False):
    declared = Path(run_root).absolute()
    if declared.is_symlink() or getattr(declared, 'is_junction', lambda: False)():
        raise ValueError('run root cannot be a link')
    root = declared.resolve(strict=True)
    output = safe(root, output_dir)
    parts = output.relative_to(root).parts
    if len(parts) != 1 or parts[0].lower() in RESERVED:
        raise ValueError('output must be a new direct child of run root, outside source folders')
    if output.exists():
        raise ValueError('output exists; choose a new delivery directory')
    state = ended(root, finalizer)
    state = dict(state, _collection_finalizer=finalizer)
    output.mkdir()
    try:
        return Collector(root, output, state).run()
    except Exception as error:
        dump(output / 'collection-error.json', {'status': 'INCOMPLETE', 'error': str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    try:
        result = collect(args.run_root, args.output_dir)
        print(json.dumps({k: result[k] for k in ('status', 'recipe', 'ranks', 'issues')}, ensure_ascii=False))
        return 0 if result['status'] == 'COMPLETE' else 2
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('ERROR: ' + str(error))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
