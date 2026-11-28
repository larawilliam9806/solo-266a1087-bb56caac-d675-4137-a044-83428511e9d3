"""Model residency manager.

Responsibilities
----------------
* Load NumPy weight files (``.npz``) from a local directory on demand.
* Account both *resident* and *loading* models against a configurable
  memory limit, using the full on-disk weight byte count for each.
* Evict only *idle* resident models (no in-flight inference and no pending
  waiter) when room is needed; if the request still does not fit, report
  "busy".
* Share a single in-flight load between concurrent requests for the same
  not-yet-resident model, without blocking inference on other models.
* Hand a completed load over to its waiters without an eviction gap: every
  waiter pre-claims an in-flight slot at the moment the model becomes
  resident, so the model can never look idle while requests are still
  waiting to attach to it.
* Propagate load failures to every waiter of that model and release the
  reserved bytes so a later request can retry.

All state transitions happen under one asyncio lock; the actual disk I/O
and NumPy math run in worker threads so the event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger("inference.manager")


class UnknownModelError(Exception):
    """No weight file exists for the requested model name."""


class BusyError(Exception):
    """The model does not fit in memory and no idle model can be evicted."""


class ModelLoadError(Exception):
    """The weight file exists but could not be loaded."""


class FeatureShapeError(Exception):
    """The feature vector does not match the model's input dimension."""


class LinearClassifier:
    """A minimal linear classifier backed by NumPy arrays.

    Weight files are uncompressed ``.npz`` archives with three arrays:
    ``W`` (n_features, n_classes), ``b`` (n_classes,) and ``labels``
    (n_classes,) of strings.
    """

    def __init__(self, W: np.ndarray, b: np.ndarray, labels: list[str]):
        self.W = W
        self.b = b
        self.labels = labels

    @classmethod
    def from_npz(cls, path: Path) -> "LinearClassifier":
        with np.load(path, allow_pickle=False) as data:
            W = np.ascontiguousarray(data["W"], dtype=np.float32)
            b = np.ascontiguousarray(data["b"], dtype=np.float32)
            labels = [str(x) for x in data["labels"].tolist()]
        if W.ndim != 2 or b.shape != (W.shape[1],) or len(labels) != W.shape[1]:
            raise ValueError(
                f"inconsistent shapes: W{W.shape}, b{b.shape}, {len(labels)} labels"
            )
        return cls(W, b, labels)

    @property
    def n_features(self) -> int:
        return int(self.W.shape[0])

    def predict(self, features: np.ndarray) -> tuple[int, str, list[float]]:
        if features.ndim != 1 or features.shape[0] != self.n_features:
            got = features.shape[0] if features.ndim == 1 else features.shape
            raise FeatureShapeError(
                f"expected {self.n_features} features, got {got}"
            )
        scores = features @ self.W + self.b
        idx = int(np.argmax(scores))
        return idx, self.labels[idx], scores.astype(np.float64).tolist()


@dataclass
class _ResidentEntry:
    name: str
    classifier: LinearClassifier
    size_bytes: int
    inflight: int = 0  # in-flight inferences plus pre-claimed waiter slots
    last_used: float = field(default_factory=time.monotonic)


@dataclass
class _LoadState:
    """Bookkeeping for one shared load and its waiting requests."""

    name: str
    path: Path
    size: int
    task: asyncio.Task | None = None
    waiters: int = 0  # requests parked on ``task``, including the loader


class ModelManager:
    """Tracks resident/loading models and enforces the memory limit."""

    def __init__(self, model_dir: str | os.PathLike, memory_limit_bytes: int):
        if memory_limit_bytes <= 0:
            raise ValueError("memory_limit_bytes must be positive")
        self._dir = Path(model_dir)
        self._limit = int(memory_limit_bytes)
        self._resident: dict[str, _ResidentEntry] = {}
        self._loading: dict[str, _LoadState] = {}
        self._used_bytes = 0       # full weight bytes of resident models
        self._reserved_bytes = 0   # full weight bytes of models being loaded
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ API

    async def infer(
        self, name: str, features: np.ndarray
    ) -> tuple[int, str, list[float]]:
        """Run one inference, loading the model first if necessary."""
        entry = await self._acquire(name)
        try:
            return await asyncio.to_thread(entry.classifier.predict, features)
        finally:
            async with self._lock:
                entry.inflight -= 1
                entry.last_used = time.monotonic()

    async def stats(self) -> dict:
        async with self._lock:
            return {
                "memory_limit_bytes": self._limit,
                "used_bytes": self._used_bytes,
                "reserved_bytes": self._reserved_bytes,
                "available_bytes": self._limit
                - self._used_bytes
                - self._reserved_bytes,
                "resident_models": [
                    {
                        "name": e.name,
                        "size_bytes": e.size_bytes,
                        # Pre-claimed waiter slots are included here, so the
                        # entry never looks idle while a handoff is pending.
                        "inflight": e.inflight,
                    }
                    for e in self._resident.values()
                ],
                "loading_models": sorted(self._loading),
            }

    async def list_models(self) -> list[dict]:
        paths = sorted(self._dir.glob("*.npz")) if self._dir.is_dir() else []
        async with self._lock:
            out = []
            for p in paths:
                name = p.stem
                if name in self._resident:
                    state = "resident"
                elif name in self._loading:
                    state = "loading"
                else:
                    state = "absent"
                out.append(
                    {"name": name, "state": state, "size_bytes": p.stat().st_size}
                )
            return out

    # ------------------------------------------------------------- internal

    def _weight_path(self, name: str) -> Path:
        if (
            not name
            or name in (".", "..")
            or "/" in name
            or "\\" in name
            or "\x00" in name
        ):
            raise UnknownModelError(f"invalid model name: {name!r}")
        path = self._dir / f"{name}.npz"
        if not path.is_file():
            raise UnknownModelError(f"unknown model: {name!r}")
        return path

    async def _acquire(self, name: str) -> _ResidentEntry:
        """Return a resident entry with an in-flight slot held for the caller.

        Concurrent requests for a non-resident model share one load task.
        When the load completes, every waiter's slot is pre-claimed on the
        new resident entry *before* any waiter can re-enter this coroutine,
        so the entry is never evictable while a handoff is pending.
        """
        while True:
            async with self._lock:
                entry = self._resident.get(name)
                if entry is not None:
                    entry.inflight += 1
                    return entry
                state = self._loading.get(name)
                if state is None:
                    # We become the loader for this model.
                    path = self._weight_path(name)
                    size = path.stat().st_size  # full weight bytes
                    self._evict_idle_locked(size, incoming=name)
                    self._reserved_bytes += size
                    state = _LoadState(
                        name=name, path=path, size=size, task=None, waiters=1
                    )
                    state.task = asyncio.create_task(self._load(state))
                    state.task.add_done_callback(self._consume_load_result)
                    self._loading[name] = state
                else:
                    # Attach to the shared load as an additional waiter.
                    state.waiters += 1

            # ``left`` makes the waiter-accounting decrement exactly-once,
            # even if cancellation strikes during the handoff lock.
            left = False
            try:
                # Wait outside the lock. shield() keeps the shared load
                # running even if this particular waiter is cancelled.
                await asyncio.shield(state.task)
                # Load succeeded. Our in-flight slot was already counted
                # when the resident entry was created; hand over from the
                # waiter count and attach to the entry.
                async with self._lock:
                    state.waiters -= 1
                    left = True
                    entry = self._resident[name]
                return entry
            except asyncio.CancelledError:
                # Only this waiter is revoked; the shared load and the other
                # waiters continue unaffected.
                async with self._lock:
                    if not left:
                        state.waiters -= 1
                    resident = self._resident.get(name)
                    if resident is not None:
                        # The load completed and had pre-claimed our slot:
                        # give it back so the model can become idle once
                        # everyone else has finished. If the entry does not
                        # exist yet, no slot was ever pre-claimed.
                        resident.inflight -= 1
                raise
            except Exception:
                # Load failure: no slot was ever pre-claimed. The shared
                # load already released its reservation; just leave the
                # waiter group and let the error propagate to this caller.
                async with self._lock:
                    if not left:
                        state.waiters -= 1
                raise

    def _evict_idle_locked(self, needed: int, incoming: str) -> None:
        """Evict LRU idle models until ``needed`` bytes fit, else raise Busy.

        An entry counts as busy (non-evictable) while it has in-flight
        inferences *or* pre-claimed slots of waiters whose load just
        completed and have not attached yet.
        """
        while self._used_bytes + self._reserved_bytes + needed > self._limit:
            idle = [e for e in self._resident.values() if e.inflight == 0]
            if not idle:
                raise BusyError(
                    f"model {incoming!r} needs {needed} bytes but only "
                    f"{self._limit - self._used_bytes - self._reserved_bytes} "
                    f"are free and no resident model is idle"
                )
            victim = min(idle, key=lambda e: e.last_used)
            logger.info(
                "evicting idle model %r (%d bytes) to make room for %r",
                victim.name,
                victim.size_bytes,
                incoming,
            )
            self._used_bytes -= victim.size_bytes
            del self._resident[victim.name]

    async def _load(self, state: _LoadState) -> _ResidentEntry:
        name, path, size = state.name, state.path, state.size
        try:
            classifier = await asyncio.to_thread(LinearClassifier.from_npz, path)
        except Exception as exc:
            async with self._lock:
                self._loading.pop(name, None)
                self._reserved_bytes -= size  # release reservation for retries
            logger.error("loading model %r failed: %s", name, exc)
            raise ModelLoadError(f"failed to load model {name!r}: {exc}") from exc
        async with self._lock:
            self._loading.pop(name, None)
            self._reserved_bytes -= size
            self._used_bytes += size
            entry = _ResidentEntry(
                name=name,
                classifier=classifier,
                size_bytes=size,
                # Pre-claim one in-flight slot per waiter. The entry is born
                # busy: until every waiter has attached and finished, any
                # contender that would have to evict it gets BusyError
                # instead of stealing a model that still has work pending.
                inflight=state.waiters,
            )
            self._resident[name] = entry
        logger.info(
            "model %r is now resident (%d bytes, %d waiter slot(s) pre-claimed)",
            name,
            size,
            entry.inflight,
        )
        return entry

    @staticmethod
    def _consume_load_result(task: asyncio.Task) -> None:
        # Retrieve the outcome so an unwatched failed task does not trigger
        # "Task exception was never retrieved" warnings. Waiters still get
        # the exception through their own ``await``.
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.debug("shared load task finished with error: %s", exc)
