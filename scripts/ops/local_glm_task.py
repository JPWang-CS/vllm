"""Run an explicitly selected cc-switch model with local native Claude Code.

Credentials are resolved in this process and passed only in the child environment.
This entry does not change provider profiles or the server-use controller.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path = Path(path)
    path.with_suffix('.stage').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    path.with_suffix('.stage').replace(path)


def inside(path, root=ROOT):
    result = Path(path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('path outside project')
    return result


def route(model, provider):
    database = Path.home() / '.cc-switch/cc-switch.db'
    connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    try:
        rows = connection.execute("SELECT name,settings_config FROM providers WHERE app_type='claude' AND name=?", (provider,)).fetchall()
    finally:
        connection.close()
    choices = []
    for name, raw in rows:
        env = json.loads(raw).get('env', {})
        models = [v for k, v in env.items() if 'MODEL' in k and isinstance(v, str)
                  and re.sub(r'\[[^\]]+\]$', '', v) == model]
        auth = next((k for k in ('ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_API_KEY') if env.get(k)), None)
        if models and auth and env.get('ANTHROPIC_BASE_URL'):
            choices.append({'provider': name, 'model': models[0], 'base': env['ANTHROPIC_BASE_URL'], 'auth': auth, 'secret': env[auth]})
    if len(choices) != 1:
        raise ValueError('requested model/provider must identify exactly one configured authenticated route')
    return choices[0]


def native_binary():
    candidate = Path(os.environ['APPDATA']) / 'npm/node_modules/@anthropic-ai/claude-code/bin/claude.exe'
    if not candidate.is_file():
        raise FileNotFoundError('native Claude Code executable unavailable')
    return candidate


def private_environment(run):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('ANTHROPIC_', 'CLAUDE_CODE_', 'MAX_THINKING_')):
            env.pop(key)
    paths = {'CLAUDE_CONFIG_DIR': 'claude', 'HOME': 'home', 'TMP': 'tmp', 'TEMP': 'tmp',
             'XDG_CACHE_HOME': 'cache', 'PIP_CACHE_DIR': 'cache/pip', 'TORCH_EXTENSIONS_DIR': 'cache/torch',
             'TRITON_CACHE_DIR': 'cache/triton', 'CUDA_CACHE_PATH': 'cache/cuda'}
    for key, suffix in paths.items():
        path = run / 'private' / suffix
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', CLAUDE_CODE_EFFORT_LEVEL='max',
               API_TIMEOUT_MS='600000', CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS='600000', CLAUDE_CODE_MAX_RETRIES='2')
    return env


def execute(run):
    spec = json.loads((run / 'LAUNCH.json').read_text(encoding='utf-8'))
    selected = route(spec['requested_model'], spec['provider'])
    env = private_environment(run)
    env.update(ANTHROPIC_MODEL=selected['model'], ANTHROPIC_BASE_URL=selected['base'])
    env[selected['auth']] = selected['secret']
    env['ANTHROPIC_DEFAULT_HAIKU_MODEL'] = selected['model']
    env['ANTHROPIC_DEFAULT_SONNET_MODEL'] = selected['model']
    env['ANTHROPIC_DEFAULT_OPUS_MODEL'] = selected['model']
    env['CLAUDE_CODE_SUBAGENT_MODEL'] = selected['model']
    command = [str(native_binary()), '--print', '--model', selected['model'], '--effort', 'max',
               '--output-format', 'stream-json', '--verbose', '--include-hook-events', '--no-session-persistence',
               '--setting-sources', '', '--strict-mcp-config', '--mcp-config', str(run / 'mcp.json'),
               '--settings', str(run / 'settings.json'), '--permission-mode', 'bypassPermissions',
               '--tools', 'Read,Glob,Grep,Edit,Write,Bash',
               '--max-turns',str(spec.get('max_turns',12)),
               '--max-budget-usd',str(spec.get('max_budget_usd',1.0))]
    save(run / 'COMMAND.json', {'argv': command, 'model': selected['model'], 'provider': selected['provider'],
                               'requested_effort': 'max', 'cli_effort': 'max', 'backend_effort': 'not_independently_observable',
                               'credentials_persisted': False, 'cwd': str(ROOT), 'started_at': time.time()})
    process = None
    code = 1
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        save(run / 'ACTIVE.json', {'pid': process.pid, 'observer_pid': os.getpid(), 'started_at': time.time()})
        process.stdin.write(Path(spec['prompt_file']).read_bytes())
        process.stdin.close()
        with (run / 'events.jsonl').open('w', encoding='utf-8') as output:
            for raw in iter(process.stdout.readline, b''):
                line = raw.decode('utf-8', errors='replace').replace(selected['secret'], '[REDACTED]')
                line = line.replace(selected['base'], '[PRIVATE_API_ENDPOINT]')
                output.write(line)
                output.flush()
        code = process.wait()
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
        save(run / 'EXIT.json', {'exit': code, 'at': time.time(), 'model': selected['model'],
                                'cli_effort': 'max', 'child_alive': bool(process and process.poll() is None)})
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'start', 'status', '_run'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--guard-file', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--provider')
    parser.add_argument('--max-turns',type=int,default=12)
    parser.add_argument('--max-budget-usd',type=float,default=1.0)
    args = parser.parse_args()
    if not 1<=args.max_turns<=50 or not 0<args.max_budget_usd<=10:
        raise ValueError('bounded max-turns and max-budget-usd are required')
    if args.action in ('start', 'check') and (not args.model or not args.provider):
        parser.error('--model and --provider are required for start/check')
    run = inside(args.run)
    if not run.is_relative_to(ROOT / 'runs'):
        raise ValueError('run must be in project runs')
    if args.action == 'status':
        for name in ('LAUNCH.json', 'ACTIVE.json', 'EXIT.json'):
            path = run / name
            if path.is_file():
                print(name, path.read_text(encoding='utf-8'))
        return 0
    if args.action == '_run':
        return execute(run)
    selected = route(args.model, args.provider)
    native_binary()
    if args.action == 'check':
        print(json.dumps({'model': selected['model'], 'provider': selected['provider'], 'cli_effort': 'max',
                          'credential_present': True, 'api_called': False}, ensure_ascii=False))
        return 0
    prompt, guard = inside(args.prompt_file), inside(args.guard_file)
    if not prompt.is_file() or not guard.is_file():
        raise FileNotFoundError('prompt and guard must exist')
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'LAUNCH.json').exists():
        raise FileExistsError('task was already submitted; inspect original task')
    # Hooks run in Git Bash on this Windows installation. Backslashes in an
    # unquoted Windows command would be consumed by Bash and fail with 127.
    # Older Claude Code treats that as nonblocking, so normalize paths and
    # translate every guard failure to the blocking exit code 2.
    command = shlex.join([Path(sys.executable).as_posix(), '-B', guard.as_posix()]) + ' || exit 2'
    save(run / 'mcp.json', {'mcpServers': {}})
    save(run / 'settings.json', {'alwaysThinkingEnabled': True, 'effortLevel': 'max',
        'hooks': {'PreToolUse': [{'matcher': '.*', 'hooks': [{'type': 'command', 'command': command}]}]}})
    save(run / 'LAUNCH.json', {'requested_model': args.model, 'provider': args.provider, 'prompt_file': str(prompt),
                             'guard_file': str(guard), 'requested_effort': 'max', 'project': str(ROOT), 'at': time.time(),
                             'max_turns':args.max_turns,'max_budget_usd':args.max_budget_usd})
    with (run / 'observer.log').open('wb') as output:
        observer = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '_run', '--run', str(run)],
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                    creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0)
    save(run / 'OBSERVER.json', {'pid': observer.pid, 'at': time.time()})
    print(json.dumps({'status': 'LOCAL_OBSERVER_STARTED', 'pid': observer.pid, 'run': str(run),
                      'model': selected['model'], 'cli_effort': 'max'}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        status = main()
    except Exception as exc:
        # Do not render exceptions from provider/network code with credentials.
        print(json.dumps({'error_type': type(exc).__name__, 'status': 'FAILED'}))
        status = 1
    raise SystemExit(status)
