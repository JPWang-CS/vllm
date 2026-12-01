import json
import pytest
from fullnet.deployment_preparation import validate_pd_port_plan


def test_probe_listeners_are_disjoint():
    services = {'producer': 24001, 'consumer': 24002, 'producer_kv': 24100}
    probes = {'http': 24301, 'producer_kv': 24400, 'consumer_kv': 24500}
    assert validate_pd_port_plan(services, probes)
    with pytest.raises(ValueError, match='disjoint'):
        validate_pd_port_plan(services, {**probes, 'http': 24001})
    with pytest.raises(ValueError, match='distinct'):
        validate_pd_port_plan(services, {**probes, 'http': 24400})
    with pytest.raises(ValueError, match='integers'):
        validate_pd_port_plan(services, {**probes, 'http': True})
