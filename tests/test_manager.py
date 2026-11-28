"""Unit tests for the ModelManager concurrency and memory semantics."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from app.manager import (
    BusyError,
    FeatureShapeError,
    LinearClassifier,
    ModelLoadError,
    ModelManager,
    UnknownModelError,
)
from util import features, write_model


def run(coro):
    return asyncio.run(coro)


async def wait_for(predicate, timeout=5.0):
    """Poll a 0-arg async predicate until it is truthy."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await predicate():
            return True
        await asyncio.sleep(0.01)
    return False


# ------------------------------------------------------------------ basics


def test_infer_basic(model_dir):
    size = write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    async def scenario():
        idx, label, scores = await mgr.infer("a", features())
        assert label == f"a_cls{idx}"
        assert len(scores) == 3
        st = await mgr.stats()
        assert st["used_bytes"] == size
        assert st["reserved_bytes"] == 0
        assert st["resident_models"][0]["inflight"] == 0

    run(scenario())


def test_unknown_model(model_dir):
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)
    with pytest.raises(UnknownModelError):
        run(mgr.infer("ghost", features()))


def test_path_traversal_rejected(model_dir):
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)
    with pytest.raises(UnknownModelError):
        run(mgr.infer("../etc/passwd", features()))


def test_feature_shape_mismatch(model_dir):
    write_model(model_dir, "a", n_features=8)
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)
    with pytest.raises(FeatureShapeError):
        run(mgr.infer("a", features(9)))


# ---------------------------------------------------------- shared loading


def test_concurrent_requests_share_one_load(model_dir, monkeypatch):
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    calls = []
    orig = LinearClassifier.from_npz

    def slow_load(path):
        calls.append(path)
        time.sleep(0.1)  # runs in a worker thread
        return orig(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        return await asyncio.gather(*[mgr.infer("a", features()) for _ in range(5)])

    results = run(scenario())
    assert len(results) == 5
    assert len(calls) == 1, "concurrent requests must share a single load"


def test_resident_models_keep_inferring_while_another_loads(
    model_dir, monkeypatch
):
    write_model(model_dir, "a")
    write_model(model_dir, "b")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig = LinearClassifier.from_npz

    def slow_load(path):
        if path.stem == "b":
            time.sleep(0.4)
        return orig(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def b_loading():
        return "b" in (await mgr.stats())["loading_models"]

    async def scenario():
        await mgr.infer("a", features())  # a becomes resident
        t_b = asyncio.create_task(mgr.infer("b", features()))
        assert await wait_for(b_loading)
        t0 = time.monotonic()
        await mgr.infer("a", features())  # must not wait for b's load
        assert time.monotonic() - t0 < 0.3
        await t_b

    run(scenario())


# ------------------------------------------------------------- load failure


def test_load_failure_reaches_all_waiters_and_releases_reservation(model_dir):
    (model_dir / "bad.npz").write_bytes(b"this is not a real npz file")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    async def scenario():
        results = await asyncio.gather(
            *[mgr.infer("bad", features()) for _ in range(3)],
            return_exceptions=True,
        )
        assert all(isinstance(r, ModelLoadError) for r in results)
        st = await mgr.stats()
        assert st["reserved_bytes"] == 0, "reservation must be released"
        assert st["loading_models"] == []
        assert st["resident_models"] == []

        # Fix the file: a later request retries and succeeds.
        write_model(model_dir, "bad")
        idx, label, _ = await mgr.infer("bad", features())
        assert label == f"bad_cls{idx}"

    run(scenario())


# ------------------------------------------------- memory limit & eviction


def test_idle_model_is_evicted_lru(model_dir):
    write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    limit = max(
        (model_dir / "a.npz").stat().st_size, size_b
    )  # room for exactly one
    mgr = ModelManager(model_dir, memory_limit_bytes=limit)

    async def scenario():
        await mgr.infer("a", features())
        await mgr.infer("b", features())  # evicts idle a
        st = await mgr.stats()
        assert [m["name"] for m in st["resident_models"]] == ["b"]
        assert st["used_bytes"] == size_b
        await mgr.infer("a", features())  # evicts b again
        st = await mgr.stats()
        assert [m["name"] for m in st["resident_models"]] == ["a"]

    run(scenario())


def test_busy_when_only_inflight_models_would_fit(model_dir, monkeypatch):
    size_a = write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    mgr = ModelManager(model_dir, memory_limit_bytes=size_a + size_b - 1)

    release = threading.Event()
    orig_predict = LinearClassifier.predict

    def blocking_predict(self, feats):
        if self.labels[0].startswith("a_"):
            release.wait(timeout=10)
        return orig_predict(self, feats)

    monkeypatch.setattr(LinearClassifier, "predict", blocking_predict)

    async def scenario():
        t_a = asyncio.create_task(mgr.infer("a", features()))

        async def a_inflight():
            st = await mgr.stats()
            return any(
                m["name"] == "a" and m["inflight"] > 0
                for m in st["resident_models"]
            )

        assert await wait_for(a_inflight)
        # a is busy inferring -> cannot be evicted -> b does not fit.
        with pytest.raises(BusyError):
            await mgr.infer("b", features())
        release.set()
        await t_a

    run(scenario())


def test_loading_models_count_against_the_limit(model_dir, monkeypatch):
    size_a = write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    write_model(model_dir, "c")
    # Room for exactly two models; all test files have equal size.
    mgr = ModelManager(model_dir, memory_limit_bytes=size_a + size_b)

    release = threading.Event()
    orig_predict = LinearClassifier.predict

    def blocking_predict(self, feats):
        if self.labels[0].startswith("a_"):
            release.wait(timeout=10)
        return orig_predict(self, feats)

    monkeypatch.setattr(LinearClassifier, "predict", blocking_predict)

    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        if path.stem == "b":
            time.sleep(0.3)
        return orig_load(path)

    monkeypatch.setattr(LinearClassifier, "from_npz", staticmethod(slow_load))

    async def scenario():
        t_a = asyncio.create_task(mgr.infer("a", features()))
        t_b = asyncio.create_task(mgr.infer("b", features()))

        async def b_reserved():
            return (await mgr.stats())["reserved_bytes"] == size_b

        assert await wait_for(b_reserved)
        # used(a) + reserved(b) already consumes the whole budget, and a is
        # in-flight (not evictable): c must be turned away as busy. If the
        # in-flight load were not accounted, c would fit exactly.
        with pytest.raises(BusyError):
            await mgr.infer("c", features())
        release.set()
        await asyncio.gather(t_a, t_b)

    run(scenario())


def test_model_larger_than_limit_is_busy(model_dir):
    size = write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=size - 1)
    with pytest.raises(BusyError):
        run(mgr.infer("a", features()))
