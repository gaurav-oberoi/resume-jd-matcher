from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_match_endpoint():
    res = client.post(
        "/api/match",
        json={
            "resume": "Python and FastAPI engineer",
            "job_description": "We need Python and Docker skills",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert "python" in body["matched_skills"]
    assert "docker" in body["missing_skills"]
    assert 0 <= body["score"] <= 100


def test_match_validation_error():
    res = client.post("/api/match", json={"resume": "", "job_description": "x"})
    assert res.status_code == 422  # pydantic rejects empty string


def test_index_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Matcher" in res.text
