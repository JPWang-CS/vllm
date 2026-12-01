import asyncio
import json
from types import SimpleNamespace

import pytest

from test_pd_readiness import RELAY


def _chat_body():
    async def body():
        return {"model": "pangu-92b", "messages": [], "stream": False}

    return SimpleNamespace(json=body)


def _run_chat(monkeypatch, params):
    replies = iter([
        (200, json.dumps({"kv_transfer_params": params}).encode(), "application/json"),
        (200, b'{"choices": []}', "application/json"),
    ])
    calls = []

    def post(url, payload):
        calls.append((url, payload))
        return next(replies)

    monkeypatch.setitem(
        RELAY.STATE,
        "urls",
        {"prefill": "http://producer", "decode": "http://consumer"},
    )
    monkeypatch.setattr(RELAY, "_post_json", post)
    response = asyncio.run(RELAY.chat(_chat_body()))
    return response, calls


def test_chat_forwards_unique_runtime_worker_ack_header(monkeypatch):
    response, calls = _run_chat(
        monkeypatch,
        {"prefill_req_id": "req-1", "workers": ["tcp://10.2.3.4:49152"]},
    )

    assert response.status_code == 200
    assert response.headers == {
        RELAY.PREFILL_REQUEST_ID_HEADER: "req-1",
        RELAY.PREFILL_ACK_ENDPOINT_HEADER: "tcp://10.2.3.4:49152",
    }
    assert calls[1][1]["kv_transfer_params"]["workers"] == ["tcp://10.2.3.4:49152"]


@pytest.mark.parametrize(
    "workers",
    [
        [],
        ["tcp://10.2.3.4:49152", "tcp://10.2.3.5:49153"],
        ["10.2.3.4:49152"],
        ["tcp://10.2.3.4:0"],
        ["tcp://10.2.3.4:65536"],
        ["tcp://bad..host:49152"],
        ["tcp://10.2.3.4:49152/path"],
        ["tcp://主机:49152"],
        [42],
    ],
)
def test_chat_does_not_invent_ack_header_for_invalid_or_nonunique_workers(
    monkeypatch, workers
):
    response, _ = _run_chat(
        monkeypatch,
        {"prefill_req_id": "req-2", "workers": workers},
    )

    assert response.status_code == 200
    assert response.headers == {RELAY.PREFILL_REQUEST_ID_HEADER: "req-2"}
