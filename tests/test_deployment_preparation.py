import copy
import pytest
from fullnet.deployment_preparation import choose_asset_strategy, validate_pd_preparation


def prepared():
    identity = {'model': 'm', 'revision': 'release-1', 'dtype': 'bf16'}
    hardware = {'family': 'a5', 'device_model': '950DT', 'connector': 'test', 'connector_version': '1', 'kv_layout': 'layout1'}
    return {'model': 'm', 'roles': {'producer': {'host': 'p'}, 'consumer': {'host': 'd'}},
            'candidates': [{'role': 'producer', 'host': 'p'}, {'role': 'consumer', 'host': 'd'}],
            'preparation': {'identity': identity,
                'asset_inventory': [{**identity, 'host': h, 'path': '/readonly/weights', 'status': 'verified',
                                     'checked_at': 1, 'shards': 4, 'expected_shards': 4} for h in ('p', 'd')],
                'roles': {r: {'hardware': copy.deepcopy(hardware), 'asset_mode': 'reuse_readonly'} for r in ('producer', 'consumer')}}}


def test_prepared_reuses_assets():
    assert validate_pd_preparation(prepared())['assets']['consumer']['mode'] == 'reuse_readonly'


@pytest.mark.parametrize('field,value', [('family', 'a3'), ('device_model', 'other'), ('connector_version', '2'), ('kv_layout', 'other')])
def test_incompatible_roles_blocked(field, value):
    spec = prepared(); spec['preparation']['roles']['consumer']['hardware'][field] = value
    with pytest.raises(ValueError): validate_pd_preparation(spec)


def test_unknown_hardware_blocked():
    spec = prepared();spec['preparation']['roles']['producer']['hardware']['family'] = 'unknown'
    with pytest.raises(ValueError):validate_pd_preparation(spec)


def test_copy_cannot_override_existing_asset():
    spec = prepared();spec['preparation']['roles']['producer']['asset_mode'] = 'server_direct'
    with pytest.raises(ValueError):validate_pd_preparation(spec)


def test_missing_preparation_blocked():
    with pytest.raises(ValueError):validate_pd_preparation({'roles': {}})


def test_missing_target_inventory_blocks_transfer():
    spec=prepared();p=spec['preparation'];inventory=p['asset_inventory'][:1]
    with pytest.raises(ValueError):choose_asset_strategy(p['identity'],'d',inventory)


def test_measured_direct_transfer():
    p=prepared()['preparation'];inventory=[p['asset_inventory'][0],{'host':'d','status':'missing'}]
    transfer={'mode':'server_direct','source_host':'p','destination_host':'d',
              'probe':{'source_host':'p','destination_host':'d','success':True,'bytes':64,'seconds':1,'checked_at':1}}
    assert choose_asset_strategy(p['identity'],'d',inventory,transfer)['mode']=='server_direct'
    transfer['probe']['success']=False
    with pytest.raises(ValueError):choose_asset_strategy(p['identity'],'d',inventory,transfer)


def test_relay_requires_permission_and_route_failure():
    p=prepared()['preparation'];inventory=[p['asset_inventory'][0],{'host':'d','status':'missing'}]
    transfer={'mode':'workstation_relay','source_host':'p','destination_host':'d'}
    with pytest.raises(ValueError):choose_asset_strategy(p['identity'],'d',inventory,transfer)
    transfer.update(relay_authorized=True,direct_failure={'source_host':'p','destination_host':'d','checked_at':1,'reason':'timeout'})
    assert choose_asset_strategy(p['identity'],'d',inventory,transfer)['mode']=='workstation_relay'


def test_wrong_model_or_incomplete_shards_not_reused():
    p=prepared()['preparation'];inventory=p['asset_inventory'];inventory[0]['revision']='other'
    with pytest.raises(ValueError):choose_asset_strategy(p['identity'],'p',inventory)


def test_public_pd_loader_rejects_missing_contract(tmp_path):
    import importlib.util, json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/ops/cross_host_case.py'
    s=importlib.util.spec_from_file_location('preparation_case_test',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    spec={'schema':m.SCHEMA,'scenario':'pd_split','case_id':'case1','model':'m',
          'roles':{r:{'host':h,'task_id':'case1','expected_world':1,'expected_ranks':[0]} for r,h in [('producer','192.0.2.1'),('consumer','192.0.2.2')]},
          'candidates':[{'role':r,'host':h,'device_ids':[0],'cpu_prepared':True,'source_ready':True,'environment_ready':True,'network_ready':True} for r,h in [('producer','192.0.2.1'),('consumer','192.0.2.2')]]}
    target=tmp_path/'case.json';target.write_text(json.dumps(spec))
    with pytest.raises(m.CaseContractError,match='preparation'):m.load_case_spec(target)
