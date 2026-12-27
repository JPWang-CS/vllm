import json
import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/ops/local_glm_task.py"


def _load(project=None):
    # The real entry point derives its project root from __file__. Give each
    # CLI test a complete miniature project, including the required runs tree.
    source = SOURCE
    if project is not None:
        source = project / "scripts" / "ops" / SOURCE.name
        source.parent.mkdir(parents=True)
        source.write_bytes(SOURCE.read_bytes())
        (project / "runs").mkdir()
    spec = importlib.util.spec_from_file_location("local_glm_task_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _paths(tmp_path):
    prompt = tmp_path / "prompt.md"
    guard = tmp_path / "guard.py"
    prompt.write_text("CPU test prompt\n", encoding="utf-8")
    guard.write_text("print('guard')\n", encoding="utf-8")
    return prompt, guard


def test_start_and_check_require_explicit_model_and_provider(tmp_path, monkeypatch):
    module = _load(tmp_path)
    prompt, guard = _paths(tmp_path)
    run = tmp_path / "runs" / "run"

    for extra in ([], ["--model", "glm-test"], ["--provider", "test-provider"]):
        monkeypatch.setattr(
            sys, "argv",
            ["local_glm_task.py", "start", "--run", str(run),
             "--prompt-file", str(prompt), "--guard-file", str(guard)] + extra,
        )
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 2

    monkeypatch.setattr(
        sys, "argv",
        ["local_glm_task.py", "check", "--run", str(run),
         "--model", "glm-test", "--provider", "test-provider"],
    )
    monkeypatch.setattr(module, "route", lambda model, provider: {
        "model": model, "provider": provider, "base": "https://private.example",
        "auth": "ANTHROPIC_AUTH_TOKEN", "secret": "secret-value",
    })
    monkeypatch.setattr(module, "native_binary", lambda: Path("claude.exe"))
    assert module.main() == 0


def test_status_and_run_reuse_launch_without_model_provider(tmp_path, monkeypatch, capsys):
    module = _load(tmp_path)
    run = tmp_path / "runs" / "run"
    run.mkdir()
    (run / "LAUNCH.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["local_glm_task.py", "status", "--run", str(run)])
    assert module.main() == 0
    assert "LAUNCH.json" in capsys.readouterr().out

    called = {}
    def fake_execute(value):
        called["run"] = value
        return 7

    monkeypatch.setattr(module, "execute", fake_execute)
    monkeypatch.setattr(sys, "argv", ["local_glm_task.py", "_run", "--run", str(run)])
    assert module.main() == 7
    assert called["run"] == run.resolve()


def test_cli_rejects_a_run_outside_the_project_runs_directory(tmp_path, monkeypatch):
    project = tmp_path / "project"
    module = _load(project)
    for location in (tmp_path / "temp", project / "wrong-subdir"):
        monkeypatch.setattr(sys, "argv", ["local_glm_task.py", "status", "--run", str(location)])
        with pytest.raises(ValueError, match="outside project|run must be in project runs"):
            module.main()


class _FakeStdin:
    def __init__(self):
        self.data = b""

    def write(self, value):
        self.data += value

    def close(self):
        return None


class _FakeStdout:
    def __init__(self, lines):
        self.lines = iter(lines + [b""])

    def readline(self):
        return next(self.lines)


class _FakeProcess:
    pid = 4242

    def __init__(self):
        self.stdin = _FakeStdin()
        self.stdout = _FakeStdout([
            b"token=secret-value endpoint=https://private.example\n",
            b"ordinary result\n",
        ])

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        return None


def test_execute_redacts_secret_and_endpoint_from_event_log(tmp_path, monkeypatch):
    module = _load()
    run = tmp_path / "run"
    run.mkdir()
    prompt = run / "prompt.md"
    prompt.write_text("prompt\n", encoding="utf-8")
    (run / "mcp.json").write_text("{}", encoding="utf-8")
    (run / "settings.json").write_text("{}", encoding="utf-8")
    (run / "LAUNCH.json").write_text(json.dumps({
        "requested_model": "glm-test",
        "provider": "test-provider",
        "prompt_file": str(prompt),
    }), encoding="utf-8")
    secret = "secret-value"
    endpoint = "https://private.example"
    monkeypatch.setattr(module, "route", lambda *_args: {
        "model": "glm-test", "provider": "test-provider", "base": endpoint,
        "auth": "ANTHROPIC_AUTH_TOKEN", "secret": secret,
    })
    monkeypatch.setattr(module, "native_binary", lambda: Path("claude.exe"))
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: _FakeProcess())

    assert module.execute(run) == 0
    events = (run / "events.jsonl").read_text(encoding="utf-8")
    command = (run / "COMMAND.json").read_text(encoding="utf-8")
    assert secret not in events
    assert endpoint not in events
    assert "[REDACTED]" in events
    assert "[PRIVATE_API_ENDPOINT]" in events
    assert secret not in command
    assert endpoint not in command
