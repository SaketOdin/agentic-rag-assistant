from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from ara.ingest import load_directory
from ara.main import create_app
from tests.conftest import SAMPLES, make_settings

ALICE = {"X-API-Key": "key-alice"}
BOB = {"X-API-Key": "key-bob"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(make_settings())) as c:
        docs = [d.model_dump() for d in load_directory(SAMPLES)]
        resp = c.post("/v1/documents", headers=ALICE, json={"documents": docs})
        assert resp.status_code == 201, resp.text
        yield c


def test_health_ready_and_metrics(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"ready": True}
    client.post("/v1/ask", headers=ALICE, json={"question": "What is the hotel cap per night?"})
    body = client.get("/metrics").text
    assert "ara_runs_total" in body and "ara_tool_calls_total" in body


def test_auth_required(client: TestClient) -> None:
    assert client.post("/v1/ask", json={"question": "hi"}).status_code == 401
    assert client.post("/v1/ask", headers={"X-API-Key": "nope"}, json={"question": "hi"}).status_code == 401


def test_ingest_requires_ingest_group(client: TestClient) -> None:
    doc = {"id": "x", "title": "X", "text": "hello"}
    assert client.post("/v1/documents", headers=BOB, json={"documents": [doc]}).status_code == 403


def test_ingest_validates_payload(client: TestClient) -> None:
    bad = {"id": "../etc/passwd", "title": "X", "text": "hello"}
    assert client.post("/v1/documents", headers=ALICE, json={"documents": [bad]}).status_code == 422


def test_ask_returns_cited_answer(client: TestClient) -> None:
    resp = client.post("/v1/ask", headers=ALICE, json={"question": "What is the hotel cap per night?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]["outcome"] == "answered"
    assert "250" in body["answer"]["text"] and "[1]" in body["answer"]["text"]
    cit = body["answer"]["citations"][0]
    assert cit["doc_id"] == "travel-expense-policy" and cit["chunk_id"].startswith("travel-expense-policy#")


def test_acl_enforced_through_the_api(client: TestClient) -> None:
    q = {"question": "What does error PAY-5021 mean?"}
    assert client.post("/v1/ask", headers=ALICE, json=q).json()["answer"]["outcome"] == "answered"
    assert client.post("/v1/ask", headers=BOB, json=q).json()["answer"]["outcome"] == "not_found"


def test_ask_streams_server_sent_events(client: TestClient) -> None:
    with client.stream("POST", "/v1/ask", headers=ALICE,
                       json={"question": "What is the status of ticket INC-1042?", "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = [json.loads(line[len("data: "):]) for line in raw.splitlines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "run_started" and types[-2:] == ["answer", "done"]
    assert {"plan", "model_turn", "tool_result", "verification"} <= set(types)
    assert "Mitigated" in events[-2]["data"]["text"]


def test_get_run_is_owner_only(client: TestClient) -> None:
    resp = client.post("/v1/ask", headers=ALICE, json={"question": "How long is parental leave?"})
    run_id = resp.json()["run_id"]
    trace = client.get(f"/v1/runs/{run_id}", headers=ALICE)
    assert trace.status_code == 200
    body = trace.json()
    assert body["status"] == "done" and body["plan"]["sub_questions"]
    assert body["tool_calls"] and body["verdicts"] and body["usage"]["total"]["calls"] > 0
    assert body["events"][-1]["type"] == "done"
    assert client.get(f"/v1/runs/{run_id}", headers=BOB).status_code == 404
    assert client.get("/v1/runs/does-not-exist", headers=ALICE).status_code == 404
