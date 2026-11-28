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


# --------------------------------------------- load -> inference handoff
#
# The bug this suite guards against: a model that has just finished a cold
# load while requests are still waiting to attach could be seen as idle
# (inflight == 0) and evicted by a contender, so the waiters were turned
# away with 503 even though their weights had just been loaded. The tests
# below drive that exact moment deterministically.


class _GatedLock:
    """asyncio.Lock stand-in that parks selected tasks at their *second*
    acquisition (the post-load handoff re-entry), while their first
    acquisition and every other task pass through. A task being cancelled
    (cleanup after a revoked request) always passes, so it can never
    deadlock inside the gate.
    """

    def __init__(self, blocked: set[asyncio.Task]):
        self._real = asyncio.Lock()
        self._blocked = blocked
        self._entered: set[asyncio.Task] = set()
        self._released = asyncio.Event()

    async def __aenter__(self):
        task = asyncio.current_task()
        cancelling = (
            task.cancelling() if hasattr(task, "cancelling") else False
        )
        if (
            task in self._blocked
            and task in self._entered
            and not cancelling
        ):
            await self._released.wait()
        await self._real.acquire()
        self._entered.add(task)
        return self

    async def __aexit__(self, *exc):
        self._real.release()

    def release_gate(self) -> None:
        self._released.set()


def test_freshly_loaded_model_with_waiters_is_not_evictable(
    model_dir, monkeypatch
):
    """Regression: the handoff gap must never expose a loaded-but-unattached
    model as idle to a contending request."""
    size_b = write_model(model_dir, "b")
    write_model(model_dir, "c")
    # One model fits; two same-size models never fit together. So c can only
    # be admitted by evicting b.
    mgr = ModelManager(model_dir, memory_limit_bytes=2 * size_b - 1)

    loaded = []
    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        loaded.append(path.stem)
        if path.stem == "b":
            time.sleep(0.3)  # runs in a worker thread
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        # Hold the two waiters at the post-load handoff: their slots are
        # pre-claimed on b's entry, but neither has attached yet.
        gate = _GatedLock(blocked=set())
        t1 = asyncio.create_task(mgr.infer("b", features()))
        t2 = asyncio.create_task(mgr.infer("b", features()))
        gate._blocked.update({t1, t2})
        mgr._lock = gate

        async def b_resident_with_pending_slots():
            st = await mgr.stats()
            return any(
                m["name"] == "b" and m["inflight"] == 2
                for m in st["resident_models"]
            )

        assert await wait_for(b_resident_with_pending_slots)

        # With the bug, b looks idle (its waiters have not attached), so it
        # gets evicted and c is admitted. With the fix, b is non-evictable
        # because two waiter slots are pending, so c gets BusyError.
        with pytest.raises(BusyError):
            await mgr.infer("c", features())

        gate.release_gate()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1[1].startswith("b_") and r2[1].startswith("b_")

        st = await mgr.stats()
        names = [m["name"] for m in st["resident_models"]]
        assert names == ["b"], "the waiters' weights must survive the handoff"
        assert st["used_bytes"] == size_b
        assert loaded == ["b"], "b must not be evicted and reloaded"

    run(scenario())


def test_waiting_requests_infer_with_the_loaded_weights(model_dir, monkeypatch):
    """After a shared load succeeds, every waiter runs inference once on the
    loaded weights (no reload, no busy errors)."""
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    calls = []
    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        calls.append(path.stem)
        time.sleep(0.2)
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        results = await asyncio.gather(
            *[mgr.infer("a", features()) for _ in range(6)]
        )
        assert all(label.startswith("a_") for _, label, _ in results)
        assert calls == ["a"], "all waiters share one load and its weights"
        st = await mgr.stats()
        assert st["resident_models"][0]["inflight"] == 0
        assert st["used_bytes"] > 0 and st["reserved_bytes"] == 0

    run(scenario())


def test_cancelling_one_waiter_only_revokes_that_request(model_dir, monkeypatch):
    """Cancellation of a waiting request must not disturb the shared load or
    the other waiters."""
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        time.sleep(0.25)
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        keep1 = asyncio.create_task(mgr.infer("a", features()))
        cancelled = asyncio.create_task(mgr.infer("a", features()))
        keep2 = asyncio.create_task(mgr.infer("a", features()))

        async def three_waiters():
            st = await mgr.stats()
            state = mgr._loading.get("a")
            return state is not None and state.waiters == 3

        assert await wait_for(three_waiters)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        r1, r2 = await asyncio.gather(keep1, keep2)
        assert r1[1].startswith("a_") and r2[1].startswith("a_")

        st = await mgr.stats()
        assert st["loading_models"] == []
        assert st["reserved_bytes"] == 0
        assert st["resident_models"][0]["name"] == "a"
        assert st["resident_models"][0]["inflight"] == 0

    run(scenario())


def test_cancelled_waiter_releases_its_preclaimed_slot(model_dir, monkeypatch):
    """A waiter cancelled at the handoff (after slots were pre-claimed) frees
    its slot so the model becomes idle and evictable again."""
    size_b = write_model(model_dir, "b")
    write_model(model_dir, "c")
    # Holds one model fully; two same-size models never fit together.
    mgr = ModelManager(model_dir, memory_limit_bytes=2 * size_b - 1)

    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        if path.stem == "b":
            time.sleep(0.25)
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        gate = _GatedLock(blocked=set())
        keep = asyncio.create_task(mgr.infer("b", features()))
        gone = asyncio.create_task(mgr.infer("b", features()))
        gate._blocked.update({keep, gone})
        mgr._lock = gate

        async def b_pending_two_slots():
            st = await mgr.stats()
            return any(
                m["name"] == "b" and m["inflight"] == 2
                for m in st["resident_models"]
            )

        assert await wait_for(b_pending_two_slots)

        # c can only fit by evicting b; b has two pending slots -> busy.
        with pytest.raises(BusyError):
            await mgr.infer("c", features())

        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone

        # One pre-claimed slot returned, but `keep` still holds one: busy.
        st = await mgr.stats()
        b_entry = next(m for m in st["resident_models"] if m["name"] == "b")
        assert b_entry["inflight"] == 1
        with pytest.raises(BusyError):
            await mgr.infer("c", features())

        gate.release_gate()
        result = await keep
        assert result[1].startswith("b_")

        # All requests finished: b is idle again and c evicts it under the
        # original LRU rule.
        st = await mgr.stats()
        b_entry = next(m for m in st["resident_models"] if m["name"] == "b")
        assert b_entry["inflight"] == 0
        await mgr.infer("c", features())
        st = await mgr.stats()
        assert [m["name"] for m in st["resident_models"]] == ["c"]

    run(scenario())


def test_failed_load_after_cancel_still_errors_other_waiters_and_retries(
    model_dir, monkeypatch
):
    """A revoked waiter does not swallow the shared load failure; the
    remaining waiters get the load error and a later request may retry."""
    (model_dir / "bad.npz").write_bytes(b"not a real npz file")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig_load = LinearClassifier.from_npz

    def slow_bad_load(path):
        if path.stem == "bad":
            time.sleep(0.25)
            raise ValueError("simulated corrupt weights")
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_bad_load)
    )

    async def scenario():
        keep = asyncio.create_task(mgr.infer("bad", features()))
        gone = asyncio.create_task(mgr.infer("bad", features()))

        async def two_waiters():
            state = mgr._loading.get("bad")
            return state is not None and state.waiters == 2

        assert await wait_for(two_waiters)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone
        with pytest.raises(ModelLoadError):
            await keep

        st = await mgr.stats()
        assert st["loading_models"] == []
        assert st["reserved_bytes"] == 0 and st["used_bytes"] == 0

        # Repair the file and restore real loading: a later request retries.
        monkeypatch.undo()
        write_model(model_dir, "bad")
        idx, label, _ = await mgr.infer("bad", features())
        assert label == f"bad_cls{idx}"

    run(scenario())


def test_random_cancellation_keeps_the_ledger_consistent(model_dir, monkeypatch):
    """Stress: cancelling a random subset of waiters at varied times leaves
    no leaked slots or reservations, and the survivors still succeed."""
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        time.sleep(0.15)
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        n = 12
        tasks = [
            asyncio.create_task(mgr.infer("a", features())) for _ in range(n)
        ]
        # Cancel roughly half of them at scattered points of the load.
        for i, t in enumerate(tasks):
            if i % 2 == 0:
                await asyncio.sleep(0.01 + 0.012 * (i % 4))
                t.cancel()

        cancelled = 0
        succeeded = 0
        for t in tasks:
            try:
                _, label, _ = await t
                assert label.startswith("a_")
                succeeded += 1
            except asyncio.CancelledError:
                cancelled += 1

        assert cancelled == n // 2
        assert succeeded == n - cancelled

        st = await mgr.stats()
        assert st["loading_models"] == []
        assert st["reserved_bytes"] == 0
        entry = st["resident_models"][0]
        assert entry["name"] == "a"
        # Every pre-claimed slot of every waiter must be fully accounted for:
        # no leaked inflight count after all tasks have settled.
        assert entry["inflight"] == 0

        # The model is idle again and behaves normally for fresh requests.
        _, label, _ = await mgr.infer("a", features())
        assert label.startswith("a_")

    run(scenario())


def test_idle_model_evictable_once_all_waiters_and_inflight_finish(
    model_dir, monkeypatch
):
    """End-to-end LRU rule after handoff: once waiting and in-flight requests
    on a model have all ended, it is evictable under the original rule."""
    size_a = write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    # One model fits; two never fit together, so b must evict idle a.
    mgr = ModelManager(model_dir, memory_limit_bytes=2 * size_a - 1)

    orig_load = LinearClassifier.from_npz

    def slow_load(path):
        if path.stem == "a":
            time.sleep(0.2)
        return orig_load(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        await asyncio.gather(
            *[mgr.infer("a", features()) for _ in range(3)]
        )
        # All waiters attached, ran and released: a is now idle.
        st = await mgr.stats()
        assert st["resident_models"][0]["inflight"] == 0

        await mgr.infer("b", features())  # LRU evicts idle a
        st = await mgr.stats()
        assert [m["name"] for m in st["resident_models"]] == ["b"]
        assert st["used_bytes"] == size_b

    run(scenario())
