import subprocess
import pytest
from fullnet import acceptance
from fullnet.pangu7b_device_guard import verify_npu_smi_output


def test_latest_selected_process_query_overrides_old_inventory():
    info = '| 1 | Ascend950DT | OK |\nNo running processes found in NPU 1\n'
    with pytest.raises(RuntimeError, match='occupied'):
        verify_npu_smi_output(info, 'a5', 1, process_text='NPU ID : 1\nProcess id:123\n')
    assert verify_npu_smi_output('| 1 | Ascend950DT | OK |', 'a5', 1,
                                process_text='NPU ID : 1\nNo process in device.')
    with pytest.raises(RuntimeError, match='occupied'):
        verify_npu_smi_output(info, 'a5', 1, process_text='NPU ID : 2\nNo process in device.')
    with pytest.raises(RuntimeError, match='health'):
        verify_npu_smi_output(info, 'a5', 1, process_text='NPU ID : 1\nNo process in device.',
                             health_text='Health Status: Critical')


def test_wait_rechecks_busy_device_but_not_other_errors(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(acceptance.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(acceptance.time, 'sleep', lambda value: clock.__setitem__(0, clock[0] + value))
    busy = subprocess.CompletedProcess([], 1, 'actual selected proc output', 'target NPU 1 is occupied or process visibility is unconfirmed')
    good = subprocess.CompletedProcess([], 0, '{}', '')
    sequence = iter([([], busy), ([], good)])
    monkeypatch.setattr(acceptance, '_npu_smi_probe', lambda *args: next(sequence))
    assert acceptance._npu_smi_probe_wait(tmp_path, {}, {}, {'wait_seconds': 30}, {}, tmp_path, 'nonce')[1].returncode == 0
    assert (tmp_path / 'logs/device-wait.jsonl').exists()
    bad = subprocess.CompletedProcess([], 1, '', 'health is not OK')
    monkeypatch.setattr(acceptance, '_npu_smi_probe', lambda *args: ([], bad))
    assert acceptance._npu_smi_probe_wait(tmp_path, {}, {}, {'wait_seconds': 30}, {}, tmp_path, 'nonce')[1] is bad


def test_zero_budget_returns_busy_result_without_retry(tmp_path, monkeypatch):
    calls = []
    busy = subprocess.CompletedProcess([], 1, 'selected proc output',
                                       'target NPU 1 is occupied or process visibility is unconfirmed')
    def probe(*args):
        calls.append(True)
        return [], busy
    monkeypatch.setattr(acceptance, '_npu_smi_probe', probe)
    monkeypatch.setattr(acceptance.time, 'sleep', lambda _: pytest.fail('zero budget must not sleep'))
    assert acceptance._npu_smi_probe_wait(tmp_path, {}, {}, {}, {}, tmp_path, 'nonce')[1] is busy
    assert len(calls) == 1
