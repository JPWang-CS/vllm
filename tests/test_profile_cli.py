"""Offline profile entry points and shared model-run measurement selection."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

from fullnet import cli, measurements, profile_recovery


def test_recovery_is_part_of_installed_package():
    assert measurements._profile_recovery() is profile_recovery
    assert Path(profile_recovery.__file__).parent.name == 'fullnet'
    assert '.agents' not in profile_recovery.__file__


def test_profile_inspect_cli_uses_saved_artifacts_without_service(tmp_path, capsys):
    trace = tmp_path / 'trace_view.json'
    trace.write_text(json.dumps({'traceEvents': [
        {'ph': 'X', 'name': 'rms', 'cat': 'aicore', 'ts': 1, 'dur': 2,
         'args': {'Device_id': 0, 'Task Type': 'AI_CORE'}}]}))
    with patch.object(cli, 'run_experiment', side_effect=AssertionError('model restarted')):
        assert cli.main(['profile', 'inspect', str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['timeline_compute_events'] == 1
    assert result['device_evidence'] is True


def test_profile_only_uses_same_run_and_never_calls_performance(tmp_path):
    path = Path(__file__).with_name('test_cli_measurements.py')
    spec = importlib.util.spec_from_file_location('measurement_fixture', path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.make_run(tmp_path, deferred=['performance'], required=['profile'])
    order = []
    def run(root, model, run_id, *, after_evaluation=None, keep_ready=False):
        order.append('existing-model-evaluation')
        after_evaluation(tmp_path, {}, fixture.result())
        return fixture.result()
    with patch.object(cli, 'run_experiment', side_effect=run) as start, \
         patch.object(cli, 'collect_profile', side_effect=lambda *a: order.append('profile')), \
         patch.object(cli, 'collect_performance', side_effect=AssertionError('P/D benchmark started')):
        assert cli.main(['--root', str(tmp_path), 'run', '--model', 'test', '--run', 'r1']) == 0
    start.assert_called_once()
    assert order == ['existing-model-evaluation', 'profile']


def test_accepted_profile_pipeline_writes_view_and_manifest(tmp_path):
    trace = tmp_path / 'trace_view.json'
    trace.write_text(json.dumps({'traceEvents': [
        {'ph': 'X', 'name': 'rms', 'cat': 'aicore', 'ts': 1, 'dur': 2,
         'args': {'Device_id': 0, 'Task Type': 'AI_CORE'}}]}))
    index = {'artifacts': [{'kind': 'trace', 'path': str(trace), 'substantive': True}]}
    result = measurements.render_profile_views(tmp_path, {}, index)
    assert result['status'] == 'passed'
    assert len(result['views']) == 1
    assert (tmp_path/'performance/timelines/trace-001.html').is_file()
    assert (tmp_path/'performance/profile-timelines.json').is_file()


def test_compressed_csv_inspection_counts_all_rows_with_bounded_examples(tmp_path, capsys):
    import gzip
    source = tmp_path/'op_summary.csv.gz'
    text = 'Task Type,Device_id,Task Duration(us)\n' + 'AI_CORE,3,2\n'*10 + 'COMMUNICATION,3,9\n'
    with gzip.open(source, 'wt', encoding='utf-8') as stream: stream.write(text)
    assert cli.main(['profile', 'inspect', str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['csv_compute_rows'] == 10
    assert result['csv'][0]['other_rows'] == 1
    assert len(result['csv'][0]['examples']) == 3
