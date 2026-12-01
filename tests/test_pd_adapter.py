"""Parity and runtime-contract checks for the migrated P/D implementation."""
import ast
import json
from pathlib import Path
import pytest
from fullnet import pd_adapter as p


def payload():
    return {'mode':'producer','case_id':'example-case','expected_samples':48,
        'runtime':{'stack_root':'/project/runtime','python':'/project/env/bin/python',
                   'cann_set_env':'/project/cann/set_env.sh','cann_prefix':'/project/cann',
                   'network_interface':'nic0'},
        'service_ports':{'producer':24001,'consumer':24002,'proxy':24003,'front':24004,
                         'log_mirror':24005,'producer_kv':24100,'consumer_kv':24200},
        'preflight_ports':{'http':24301,'producer_kv':24400,'consumer_kv':24500}}


def test_explicit_runtime_and_ports_propagate_without_private_defaults():
    value=payload();p.configure_runtime(value)
    assert p.resolve_service_ports(value)==value['service_ports']
    env=p.role_env('/project/runtime','producer','role-host',2)
    assert env['ASCEND_HOME_PATH']=='/project/cann'
    assert env['GLOO_SOCKET_IFNAME']=='nic0'
    argv=p.role_argv(Path('/project'),'producer','role-host','/weights',24001,24100)
    assert argv[0]=='/project/env/bin/python'
    assert json.loads(argv[argv.index('--kv-transfer-config')+1])['kv_port']==24100
    assert p.FROZEN_DATASET_ROWS==48


def test_runtime_missing_fails_before_any_service_launch(monkeypatch):
    monkeypatch.setattr(p.subprocess,'Popen',lambda *a,**k:pytest.fail('service launched'))
    with pytest.raises(ValueError,match='runtime.stack_root'):
        p.configure_runtime({'mode':'producer'})


def test_probe_service_collision_fails_before_launch():
    value=payload();value['preflight_ports']['http']=24001
    with pytest.raises(ValueError):p.configure_runtime(value)


def test_finalizer_can_use_installed_environment_without_sdk_initialization():
    p.configure_runtime({'mode':'finalize'})
    assert p.CANN_PREFIX==''
    assert p.VENV_PY


def test_proven_startup_and_cleanup_functions_are_retained():
    # These names form the role -> frontend -> evaluator -> external cleanup chain.
    for name in ['RoleRunner','run_front','run_front_orchestrator_child',
                 'run_pre_model_prepare','terminate_process','wait_http_ready','run_finalize']:
        assert callable(getattr(p,name))
    root=Path(__file__).resolve().parents[1]
    source=ast.parse((root/'src/fullnet/pd_adapter.py').read_text(encoding='utf-8'))
    original_path=root/'runs/framework-finish-20261130/repair/a5_pd_entry.py'
    if not original_path.exists():return
    original=ast.parse(original_path.read_text(encoding='utf-8'))
    funcs=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
    actual,baseline=funcs(source),funcs(original)
    for name in ['terminate_process','wait_http_ready','parse_mapping','driver_board_gate',
                 'acl_runtime_check','source_exec','role_argv','run_front','run_finalize']:
        assert actual[name]==baseline[name],name
