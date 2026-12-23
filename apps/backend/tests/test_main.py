"""API endpoint tests."""

from fastapi.testclient import TestClient

from mix_copilot_backend.main import app


def test_root_returns_application_identity() -> None:
    """The root endpoint returns the public application identity."""
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"name": "Mix Copilot", "version": "0.1.0"}
