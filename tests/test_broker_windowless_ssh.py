"""The broker suppresses SSH configuration console windows only in its own process."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('platform', ['nt', 'posix'])
def test_ssh_run_preserves_arguments_and_adds_windows_no_window(monkeypatch, platform):
    source = Path(__file__).resolve().parents[1]/'scripts/ops/registered_fleet_bridge.py'
    spec = importlib.util.spec_from_file_location('quiet_bridge', source)
    bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)
    monkeypatch.setattr(bridge, 'os', SimpleNamespace(name=platform))
    calls = []
    def run(*args, **kwargs):
        calls.append((args, kwargs)); return 'result'
    original = SimpleNamespace(CREATE_NO_WINDOW=0x08000000, run=run, Popen=object())
    adapter = bridge.WindowlessSubprocess(original)
    argv = ['ssh', '-G', 'registered-alias']
    assert adapter.run(argv, capture_output=True, creationflags=512) == 'result'
    assert calls == [((argv,), {'capture_output': True,
                              'creationflags': 512 | (0x08000000 if platform=='nt' else 0)})]
    assert adapter.Popen is original.Popen
    assert original.run is run
