import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import api


@pytest.fixture
def client(monkeypatch):
    # TestClient used WITHOUT `with` does not run startup, so no Groq key or CSV is needed.
    api.app.state.client = object()
    api.app.state.retriever = object()
    seen = {}

    def fake_classify(client, text):
        seen["query"] = text
        return "Billing & Subscription"

    monkeypatch.setattr(api.pipeline, "classify_intent", fake_classify)
    monkeypatch.setattr(
        api.pipeline,
        "draft_reply",
        lambda c, r, t, i, k=3: (
            "Could you DM us your account email so the billing team can review?",
            [{"customer_text": "charged twice", "reply_text": "Please DM us.", "similarity": 0.61}],
        ),
    )
    monkeypatch.setattr(
        api.pipeline,
        "decide_escalation",
        lambda c, t, i, rt, rp: ("ESCALATE", "Involves a charge that needs human verification."),
    )
    test_client = TestClient(api.app)
    test_client.seen = seen
    return test_client


def test_root_hello(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["docs"] == "/docs"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_structured_response(client):
    r = client.post("/ask", json={"query": "I was charged twice this month"})
    assert r.status_code == 200
    data = r.json()
    assert data["intent"] == "Billing & Subscription"
    assert data["decision"] == "ESCALATE"
    assert data["grounding"][0]["similarity"] == 0.61
    assert set(data) == {"intent", "drafted_reply", "decision", "reason", "grounding"}


def test_ask_strips_whitespace(client):
    client.post("/ask", json={"query": "   charged twice   "})
    assert client.seen["query"] == "charged twice"


@pytest.mark.parametrize("payload", [
    {"query": ""},            # empty
    {"query": "    "},        # blank
    {"query": "x" * 2001},    # too long
    {},                       # field missing
    {"query": 123},           # wrong type
])
def test_ask_rejects_bad_input(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_returns_502_when_llm_fails(client, monkeypatch):
    def boom(client, text):
        raise RuntimeError("Failed after 6 attempts")
    monkeypatch.setattr(api.pipeline, "classify_intent", boom)
    r = client.post("/ask", json={"query": "hello there"})
    assert r.status_code == 502
