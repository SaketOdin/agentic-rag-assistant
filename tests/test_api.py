from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ara.ingest import load_directory
from ara.main import create_app
from tests import files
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


def _upload(client: TestClient, name: str, data: bytes, headers: dict[str, str] = ALICE, **form: str) -> Any:
    return client.post("/v1/documents/upload", headers=headers, files={"file": (name, data)}, data=form)


def test_uploaded_pdf_is_answered_with_its_page(client: TestClient) -> None:
    data = files.pdf("Welcome to the office guide.", "The parking garage code is 4711.")
    resp = _upload(client, "office-guide.pdf", data)
    assert resp.status_code == 201, resp.text
    assert resp.json()["document"]["id"] == "office-guide.pdf" and resp.json()["status"] == "created"
    answer = client.post("/v1/ask", headers=BOB, json={"question": "What is the parking garage code?"}).json()
    assert "4711" in answer["answer"]["text"]
    assert answer["answer"]["citations"][0]["location"] == "page 2"

    assert _upload(client, "office-guide.pdf", data).json()["status"] == "unchanged"
    changed = _upload(client, "office-guide.pdf", files.pdf("The parking garage code is 9000.")).json()
    assert changed["document"]["version"] == 2
    answer = client.post("/v1/ask", headers=BOB, json={"question": "What is the parking garage code?"}).json()
    assert "9000" in answer["answer"]["text"] and "4711" not in answer["answer"]["text"]

    assert client.delete("/v1/documents/office-guide.pdf", headers=BOB).status_code == 403
    assert client.delete("/v1/documents/office-guide.pdf", headers=ALICE).status_code == 204
    assert client.delete("/v1/documents/office-guide.pdf", headers=ALICE).status_code == 404
    answer = client.post("/v1/ask", headers=BOB, json={"question": "What is the parking garage code?"}).json()
    assert answer["answer"]["outcome"] == "not_found"


def test_upload_errors_are_clear(client: TestClient) -> None:
    assert _upload(client, "a.pdf", files.pdf("x"), headers=BOB).status_code == 403
    assert _upload(client, "a.exe", b"MZ").status_code == 415
    assert _upload(client, "a.pdf", b"broken").status_code == 422
    assert "no text" in _upload(client, "scan.pdf", files.pdf("")).json()["detail"]
    assert _upload(client, "a.txt", b"x", doc_id="../a").status_code == 422
    assert _upload(client, "a b.txt", b"one").status_code == 201
    clash = _upload(client, "a-b.txt", b"two")
    assert clash.status_code == 409 and "a b.txt" in clash.json()["detail"]
    assert _upload(client, "a-b.txt", b"two", doc_id="a-b.txt").status_code == 201


def test_upload_size_limit() -> None:
    with TestClient(create_app(make_settings(max_upload_mb=1))) as c:
        assert _upload(c, "a.txt", b"x" * (1024 * 1024 + 1)).status_code == 413


def test_readers_are_kept_and_the_list_respects_them(client: TestClient) -> None:
    _upload(client, "plan.txt", b"The merger is code-named Osprey.", acl_groups="exec")
    _upload(client, "plan.txt", b"The merger is code-named Heron.")
    mine = {d["id"]: d for d in client.get("/v1/documents", headers=ALICE).json()}
    assert mine["plan.txt"]["acl_groups"] == ["exec"] and mine["plan.txt"]["version"] == 2
    assert "content_hash" not in mine["plan.txt"]
    theirs = {d["id"] for d in client.get("/v1/documents", headers=BOB).json()}
    assert "employee-handbook" in theirs and "plan.txt" not in theirs and "project-falcon" not in theirs
    assert client.get("/v1/documents").status_code == 401


def test_feedback_is_stored_with_the_run(client: TestClient) -> None:
    asked = client.post("/v1/ask", headers=ALICE, json={"question": "How long is parental leave?"})
    run = asked.json()["run_id"]
    body = {"helpful": False, "comment": "Too short"}
    assert client.post(f"/v1/runs/{run}/feedback", headers=BOB, json=body).status_code == 404
    assert client.post(f"/v1/runs/{run}/feedback", headers=ALICE, json=body).status_code == 204
    assert client.get(f"/v1/runs/{run}", headers=ALICE).json()["feedback"] == body


def test_page_is_served_with_a_strict_policy(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200
