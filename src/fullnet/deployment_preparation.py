"""Asset and hardware contracts checked before cross-host P/D submission.

Remote inventories are produced on the target using check_local_assets. The
model-start asset gate still revalidates the selected directory on that host.
"""
from pathlib import PurePosixPath


def validate_pd_port_plan(service_ports, probe_ports):
    """Communication probes use explicitly separate listeners from model services."""
    if not isinstance(service_ports, dict) or not isinstance(probe_ports, dict):
        raise ValueError('service and preflight ports must be mappings')
    if set(probe_ports) != {'http', 'producer_kv', 'consumer_kv'}:
        raise ValueError('preflight ports require http, producer_kv and consumer_kv')
    values = list(service_ports.values()) + list(probe_ports.values())
    if any(type(port) is not int or not 0 < port < 65536 for port in values):
        raise ValueError('ports must be integers between 1 and 65535')
    if len(set(probe_ports.values())) != len(probe_ports):
        raise ValueError('preflight listeners must use distinct ports')
    if set(service_ports.values()) & set(probe_ports.values()):
        raise ValueError('preflight and service ports must be disjoint')
    return True


def identity_matches(record, identity):
    return all(record.get(key) == identity.get(key) for key in ('model', 'revision', 'dtype'))


def verified_asset(record, identity):
    path = record.get('path', '')
    return (identity_matches(record, identity) and record.get('status') == 'verified'
            and PurePosixPath(path).is_absolute() and '..' not in PurePosixPath(path).parts
            and bool(record.get('host')) and record.get('checked_at', 0) > 0
            and record.get('shards', 0) > 0 and record.get('shards') == record.get('expected_shards'))


def choose_asset_strategy(identity, host, inventory, transfer=None):
    """Reuse a verified destination asset; otherwise require a measured route."""
    local = [x for x in inventory if x.get('host') == host and verified_asset(x, identity)]
    if local:
        return {'mode': 'reuse_readonly', 'host': host, 'path': local[0]['path']}
    if not any(x.get('host') == host and x.get('status') == 'missing' for x in inventory):
        raise ValueError('destination asset inventory is required before transfer')
    transfer = transfer or {}
    source = next((x for x in inventory if x.get('host') == transfer.get('source_host')
                   and verified_asset(x, identity)), None)
    if source is None or transfer.get('destination_host') != host:
        raise ValueError('transfer needs a verified source and matching destination')
    mode = transfer.get('mode')
    if mode == 'server_direct':
        probe = transfer.get('probe', {})
        if (probe.get('source_host') != source['host'] or probe.get('destination_host') != host
                or probe.get('success') is not True or probe.get('bytes', 0) <= 0
                or probe.get('seconds', 0) <= 0 or probe.get('checked_at', 0) <= 0):
            raise ValueError('server-direct transfer requires successful measured route evidence')
    elif mode == 'workstation_relay':
        failure = transfer.get('direct_failure', {})
        if (transfer.get('relay_authorized') is not True or not failure.get('reason')
                or failure.get('source_host') != source['host'] or failure.get('destination_host') != host
                or failure.get('checked_at', 0) <= 0):
            raise ValueError('relay needs explicit authorization and direct-route failure evidence')
    else:
        raise ValueError('choose server_direct; workstation relay is never a default')
    return {'mode': mode, 'host': host, 'path': source['path'], 'source_host': source['host']}


def validate_pd_preparation(spec):
    """Reject an unprepared or incompatible new P/D manifest before inventory."""
    preparation = spec.get('preparation')
    if not isinstance(preparation, dict):
        raise ValueError('P/D preparation contract is required')
    identity = preparation.get('identity', {})
    if identity.get('model') != spec.get('model') or any(not identity.get(k) for k in ('revision', 'dtype')):
        raise ValueError('P/D needs exact model, revision and dtype identity')
    inventory = preparation.get('asset_inventory')
    if not isinstance(inventory, list) or not all(isinstance(x, dict) for x in inventory):
        raise ValueError('P/D asset inventory is required')
    roles = preparation.get('roles', {})
    hardware = []
    decisions = {}
    for role, binding in spec['roles'].items():
        details = roles.get(role, {})
        platform = details.get('hardware', {})
        if platform.get('family') not in ('a2', 'a3', 'a5'):
            raise ValueError('unknown P/D hardware family')
        if any(not isinstance(platform.get(k), str) or not platform[k].strip()
               for k in ('device_model', 'connector', 'connector_version', 'kv_layout')):
            raise ValueError('P/D hardware, connector version and KV layout must be explicit')
        hardware.append(tuple(platform[k] for k in ('family', 'device_model', 'connector', 'connector_version', 'kv_layout')))
        decisions[role] = choose_asset_strategy(identity, binding['host'], inventory, details.get('transfer'))
        if details.get('asset_mode') != decisions[role]['mode']:
            raise ValueError('P/D asset decision must reuse an existing verified asset first')
        if any(c['host'] != binding['host'] for c in spec['candidates'] if c['role'] == role):
            raise ValueError('prepare a separate compatible case for each selected host pair')
    if len(set(hardware)) != 1:
        raise ValueError('P/D roles require matching hardware family/model, connector version and KV layout')
    return {'assets': decisions, 'hardware_compatible': True, 'runtime_kv_probe_required': True}
