"""CPU-only tests for pre-model preflight ownership and reuse."""

from __future__ import annotations

import copy
import json
import sys
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone

import pytest

import fullnet.acceptance as acceptance
import fullnet.execution as execution
from fullnet.store import write_json


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _make_run(tmp_path, *, actor_offset_seconds=0):
    run = tmp_path / "run"
    validation = run / "validation"
    validation.mkdir(parents=True)

    now = datetime.now(timezone.utc)
    observed_at = now - timedelta(seconds=1)
    checked_at = now - timedelta(milliseconds=500)
    contract = {
        "schema": "fullnet_acceptance_contract",
        "version": 2,
        "run": str(run.resolve()),
        "devices": ["0", "2"],
        "identity": {"weights": "fixture-weights", "revision": "r1"},
        "python": sys.executable,
        "freshness_ttl_seconds": 30,
    }

    common = {
        "status": "passed",
        "run": contract["run"],
        "identity": contract["identity"],
        "source": "cpu-test-preflight",
        "observed_at": _iso(observed_at),
        "nonce": "preflight-test-nonce",
    }
    evidence = {
        "assets": {**common},
        "device_gate": {
            **common,
            "devices": ["0", "2"],
            "healthy": True,
            "idle": True,
            "external_processes": [],
            "mapping": [
                {"physical_id": 10, "runtime_device": 0},
                {"physical_id": 12, "runtime_device": 2},
            ],
        },
        "model_import": {
            **common,
            "python": sys.executable,
            "python_path": sys.executable,
            "model_class": "FixtureModel",
            "classfile": str(run / "fixture_model.py"),
            "plugins_loaded": True,
            "plugin_loader_status": "passed",
        },
    }
    stages = {}
    for stage, item_evidence in evidence.items():
        item = {
            "status": "passed",
            "adapter": "external-structured",
            "started_at": _iso(observed_at - timedelta(milliseconds=100)),
            "checked_at": _iso(checked_at),
            "freshness_checked": True,
            "freshness_ttl_seconds": contract["freshness_ttl_seconds"],
            "evidence": item_evidence,
        }
        stages[stage] = item
        write_json(validation / f"preflight-{stage}.json", {
            "stage": stage,
            "checked_at": item["checked_at"],
            "freshness_ttl_seconds": item["freshness_ttl_seconds"],
            "evidence": item_evidence,
        })

    write_json(run / "state.json", {"phase": "plan", "phases": {}})
    write_json(run / "acceptance.json", {"contract": contract, "stages": stages})

    actor = {
        "pid": 321,
        "start_ticks": 987654,
        "created_epoch": now.timestamp() + actor_offset_seconds,
        "argv": [sys.executable, "-m", "fixture.server", "--model", "fixture-weights"],
        "runtime_devices": ["0", "2"],
    }
    return run, contract, actor


def test_record_and_reuse_pre_model_handoff_preserves_original_receipts(monkeypatch, tmp_path):
    run, contract, actor = _make_run(tmp_path)
    monkeypatch.setattr(acceptance, "_pre_model_actor", lambda pid: copy.deepcopy(actor))

    owner_path = acceptance.record_pre_model_handoff(run, actor["pid"], actor["argv"])
    assert owner_path == str(run / "validation" / "pre-model-owner.json")
    owner = json.loads((run / "validation" / "pre-model-owner.json").read_text())
    assert owner["run"] == contract["run"]
    assert owner["identity"] == contract["identity"]
    assert owner["pid"] == actor["pid"]
    assert owner["start_ticks"] == actor["start_ticks"]
    assert owner["argv"] == actor["argv"]

    assert acceptance.reuse_pre_model_preflight(run, owner_path) is True
    reuse = json.loads((run / "validation" / "pre-model-reuse.json").read_text())
    assert reuse["owner"] == owner_path
    assert reuse["pid"] == actor["pid"]
    assert reuse["original_receipts_preserved"] is True


@pytest.mark.parametrize("mutation", ["missing", "changed"])
def test_reuse_rejects_missing_or_changed_original_receipt(monkeypatch, tmp_path, mutation):
    run, _, actor = _make_run(tmp_path)
    monkeypatch.setattr(acceptance, "_pre_model_actor", lambda pid: copy.deepcopy(actor))
    owner_path = acceptance.record_pre_model_handoff(run, actor["pid"], actor["argv"])

    receipt = run / "validation" / "preflight-device_gate.json"
    if mutation == "missing":
        receipt.unlink()
    else:
        saved = json.loads(receipt.read_text())
        saved["evidence"]["source"] = "tampered-after-preflight"
        write_json(receipt, saved)

    with pytest.raises(acceptance.AcceptanceBlocked, match="device_gate has no intact original pre-model receipt"):
        acceptance.reuse_pre_model_preflight(run, owner_path)


@pytest.mark.parametrize("identity_field", ["pid", "start_ticks", "argv", "runtime_devices"])
def test_reuse_rejects_changed_process_or_device_identity(monkeypatch, tmp_path, identity_field):
    run, _, actor = _make_run(tmp_path)
    initial_actor = copy.deepcopy(actor)
    monkeypatch.setattr(acceptance, "_pre_model_actor", lambda pid: copy.deepcopy(initial_actor))
    owner_path = acceptance.record_pre_model_handoff(run, actor["pid"], actor["argv"])

    changed_actor = copy.deepcopy(actor)
    if identity_field == "pid":
        owner = json.loads((run / "validation" / "pre-model-owner.json").read_text())
        owner["pid"] = 999
        write_json(run / "validation" / "pre-model-owner.json", owner)

        def fake_actor(pid):
            raise acceptance.AcceptanceBlocked(f"unknown mocked PID: {pid}")

        monkeypatch.setattr(acceptance, "_pre_model_actor", fake_actor)
    else:
        if identity_field == "start_ticks":
            changed_actor["start_ticks"] += 1
        elif identity_field == "argv":
            changed_actor["argv"] = [sys.executable, "-m", "different.server"]
        else:
            changed_actor["runtime_devices"] = ["2", "0"]
        monkeypatch.setattr(acceptance, "_pre_model_actor", lambda pid: copy.deepcopy(changed_actor))

    expected = "unknown mocked PID" if identity_field == "pid" else "process or device identity changed"
    with pytest.raises(acceptance.AcceptanceBlocked, match=expected):
        acceptance.reuse_pre_model_preflight(run, owner_path)


def test_record_rejects_model_started_before_preflight(monkeypatch, tmp_path):
    run, _, actor = _make_run(tmp_path, actor_offset_seconds=-2)
    monkeypatch.setattr(acceptance, "_pre_model_actor", lambda pid: copy.deepcopy(actor))

    with pytest.raises(acceptance.AcceptanceBlocked, match="was not valid before this model started"):
        acceptance.record_pre_model_handoff(run, actor["pid"], actor["argv"])


def test_record_rejects_model_started_after_preflight_expired(monkeypatch, tmp_path):
    run, _, actor = _make_run(tmp_path, actor_offset_seconds=31)
    monkeypatch.setattr(acceptance, "_pre_model_actor", lambda pid: copy.deepcopy(actor))

    with pytest.raises(acceptance.AcceptanceBlocked, match="was not valid before this model started"):
        acceptance.record_pre_model_handoff(run, actor["pid"], actor["argv"])


def _stub_execution_state(monkeypatch, tmp_path, state):
    run = tmp_path / "run"
    run.mkdir()
    config = {"acceptance_contract": {}, "resolved_changes": []}

    monkeypatch.setattr(execution, "experiment", lambda root, model, run_id: run)

    def fake_read_json(path):
        return config if str(path).endswith("config.json") else state

    monkeypatch.setattr(execution, "read_json", fake_read_json)
    monkeypatch.setattr(execution, "RunLock", lambda path: nullcontext())
    return run


@pytest.mark.parametrize(
    "phase,state_phases",
    [
        ("startup", {}),
        ("model_import", {"execution": {"status": "running"}}),
    ],
)
def test_execution_rejects_explicit_handoff_after_start_or_execution(
    monkeypatch, tmp_path, phase, state_phases
):
    _stub_execution_state(monkeypatch, tmp_path, {"phase": phase, "phases": state_phases})

    with pytest.raises(ValueError, match="pre-model handoff is only allowed before execution starts"):
        execution.run_experiment(tmp_path, "fixture", "run", pre_model_handoff="handoff.json")


def test_execution_preserves_normal_started_phase_rejection(monkeypatch, tmp_path):
    _stub_execution_state(monkeypatch, tmp_path, {"phase": "assets", "phases": {}})

    with pytest.raises(ValueError, match="this experiment has already started"):
        execution.run_experiment(tmp_path, "fixture", "run")


@pytest.mark.parametrize("phase", ["plan", "assets", "device_gate", "model_import"])
def test_execution_allows_explicit_handoff_only_before_execution(monkeypatch, tmp_path, phase):
    _stub_execution_state(monkeypatch, tmp_path, {"phase": phase, "phases": {}})

    class GuardReached(Exception):
        pass

    @contextmanager
    def marker():
        raise GuardReached
        yield  # pragma: no cover

    monkeypatch.setattr(execution, "graceful_termination", marker)
    with pytest.raises(GuardReached):
        execution.run_experiment(tmp_path, "fixture", "run", pre_model_handoff="handoff.json")
