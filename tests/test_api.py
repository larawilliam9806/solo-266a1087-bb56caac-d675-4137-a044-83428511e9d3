"""API-level tests through the FastAPI app."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from app.manager import ModelManager
from util import write_model


def make_client(model_dir, limit=1 << 20) -> TestClient:
    mgr = ModelManager(model_dir, memory_limit_bytes=limit)
    return TestClient(create_app(mgr))


def test_healthz(model_dir):
    with make_client(model_dir) as c:
        r = c.get("/healthz")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_infer_ok(model_dir):
    write_model(model_dir, "a", n_features=4, n_classes=2)
    with make_client(model_dir) as c:
        r = c.post(
            "/infer", json={"model": "a", "features": [0.1, 0.2, 0.3, 0.4]}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["model"] == "a"
        assert body["label"] == f"a_cls{body['class_index']}"
        assert len(body["scores"]) == 2


def test_unknown_model_404(model_dir):
    with make_client(model_dir) as c:
        r = c.post("/infer", json={"model": "ghost", "features": [1.0]})
        assert r.status_code == 404


def test_feature_shape_400(model_dir):
    write_model(model_dir, "a", n_features=4)
    with make_client(model_dir) as c:
        r = c.post("/infer", json={"model": "a", "features": [1.0, 2.0]})
        assert r.status_code == 400


def test_busy_503(model_dir):
    size = write_model(model_dir, "a")
    with make_client(model_dir, limit=size - 1) as c:
        r = c.post(
            "/infer", json={"model": "a", "features": [0.0] * 8}
        )
        assert r.status_code == 503
        assert r.headers.get("retry-after") == "1"


def test_models_and_stats_endpoints(model_dir):
    write_model(model_dir, "a")
    with make_client(model_dir) as c:
        listing = c.get("/models").json()["models"]
        assert listing[0]["name"] == "a"
        assert listing[0]["state"] == "absent"

        c.post("/infer", json={"model": "a", "features": [0.0] * 8})

        listing = c.get("/models").json()["models"]
        assert listing[0]["state"] == "resident"
        st = c.get("/stats").json()
        assert st["used_bytes"] == listing[0]["size_bytes"]
        assert st["memory_limit_bytes"] == 1 << 20
