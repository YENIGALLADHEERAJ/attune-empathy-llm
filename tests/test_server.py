from fastapi.testclient import TestClient

from emo.safety import SAFE_MESSAGE
from emo.server import create_app


def fake(messages):
    return "emotion: joy\nThat's wonderful."


def client():
    return TestClient(create_app(fake))


def test_health_status_ok():
    assert client().get("/api/health").json()["status"] == "ok"


def test_respond_returns_emotion_and_reply():
    r = client().post("/api/respond", json={"text": "I got the job!"})
    assert r.status_code == 200
    assert r.json()["emotion"] == "joy"
    assert r.json()["reply"] == "That's wonderful."


def test_respond_crisis_is_blocked():
    r = client().post("/api/respond", json={"text": "I want to kill myself"})
    assert r.json()["blocked"] is True
    assert r.json()["reply"] == SAFE_MESSAGE


def test_respond_empty_body_text_is_handled():
    r = client().post("/api/respond", json={})
    assert r.status_code == 200
    assert r.json()["emotion"] is None


def test_respond_wrong_type_is_422():
    assert client().post("/api/respond", json={"text": 5}).status_code == 422


def test_health_reports_ready_when_generator_injected():
    assert client().get("/api/health").json() == {"status": "ok", "ready": True}


def test_rate_limit_returns_429_after_limit():
    c = TestClient(create_app(fake, rate_limit=(2, 60)))
    codes = [c.post("/api/respond", json={"text": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_cors_rejects_unknown_origin():
    r = client().post("/api/respond", json={"text": "hi"}, headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers
