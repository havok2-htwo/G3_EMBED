from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from . import g3_debug
from .genesis_embed_server_globals import batch_history, batch_runtime_state, batch_state_lock, without_end_time
from .genesis_embed_server_runtime import EncodeResult, RuntimeKey, build_runtime_key


# Queued requests one batch may skip (other model or settings, or too big for the room left) before it runs,
# so a deep queue is not scanned to its end for every batch.
MAX_DEFERRED_PER_BATCH = 64


def prune_batch_history(max_age_s: float) -> None:
    """Forget the batches that ended more than max_age_s ago (called by g3_debug.py while debug is off)."""
    with batch_state_lock:
        g3_debug.drop_ended(batch_history, lambda batch: batch["ended"], max_age_s)
        if not batch_history:
            # The latest batch is as old: its values go too, the totals stay.
            batch_runtime_state.update({
                "last_batch_completed_at": None,
                "last_batch_duration_ms": None,
                "last_batch_texts_per_second": None,
            })


@dataclass
class EmbedBatchRequest:
    request_id: str
    model_id: str
    texts: list[str]
    runtime_key: RuntimeKey
    future: asyncio.Future[EncodeResult]
    enqueued_at: float
    # The request's settings snapshot, so the batch encodes with the token window its texts were validated against.
    settings: dict[str, Any]
    # Token count per text from the request's length check, None when it was not counted (truncating requests).
    token_counts: list[int] | None = None


class EmbedBatchManager:
    def __init__(self, encoder: Callable[..., Awaitable[EncodeResult]]):
        self._encoder = encoder
        self._queue: asyncio.Queue[EmbedBatchRequest] = asyncio.Queue()
        # Requests a batch skipped, oldest first; the next batch takes them before the queue, so they keep their turn.
        self._skipped: deque[EmbedBatchRequest] = deque()
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._stopping.clear()
            self._worker_task = asyncio.create_task(self._worker())
            with batch_state_lock:
                batch_runtime_state["worker_running"] = True

    async def stop(self) -> None:
        self._stopping.set()
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        with batch_state_lock:
            batch_runtime_state["worker_running"] = False
            batch_runtime_state["queue_size"] = 0

    async def enqueue(
        self, model_id: str, texts: list[str], settings: dict[str, Any], token_counts: list[int] | None = None
    ) -> EncodeResult:
        runtime_key, _, _ = build_runtime_key(model_id, settings)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[EncodeResult] = loop.create_future()
        request = EmbedBatchRequest(
            request_id=uuid.uuid4().hex[:12],
            model_id=runtime_key.model_id,
            texts=texts,
            runtime_key=runtime_key,
            future=future,
            enqueued_at=time.perf_counter(),
            settings=dict(settings),
            token_counts=list(token_counts) if token_counts is not None and len(token_counts) == len(texts) else None,
        )
        await self._queue.put(request)
        with batch_state_lock:
            batch_runtime_state["queue_size"] = self.queue_depth()
        try:
            return await future
        finally:
            request = future = None  # an error keeps this frame and is kept by the future: a circle, with the texts in it

    def queue_depth(self) -> int:
        """Requests waiting for the batch worker (the batch being encoded is not counted)."""
        return self._queue.qsize() + len(self._skipped)

    def snapshot(self) -> dict[str, Any]:
        with batch_state_lock:
            payload = dict(batch_runtime_state)
            payload["recent_batches"] = without_end_time(batch_history)
            payload["queue_size"] = self.queue_depth()
        return payload

    async def _worker(self) -> None:
        while not self._stopping.is_set():
            first = self._skipped.popleft() if self._skipped else await self._queue.get()
            skipped, self._skipped = self._skipped, deque()
            group = [first]
            deferred: list[EmbedBatchRequest] = []
            max_texts, max_chars, wait_seconds = self._limits()
            current_texts = len(first.texts)
            current_chars = sum(len(text) for text in first.texts)
            # The window runs from the request's arrival, not from here: one that already waited behind the
            # previous batch goes out with whatever is queued instead of waiting batch_wait_time_ms again.
            deadline = first.enqueued_at + wait_seconds

            while current_texts < max_texts and current_chars < max_chars and len(deferred) < MAX_DEFERRED_PER_BATCH:
                if skipped:
                    candidate = skipped.popleft()
                else:
                    try:
                        candidate = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        timeout = deadline - time.perf_counter()
                        if timeout <= 0:
                            break
                        try:
                            candidate = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                        except asyncio.TimeoutError:
                            break
                candidate_texts = len(candidate.texts)
                candidate_chars = sum(len(text) for text in candidate.texts)
                can_join = (
                    candidate.runtime_key == first.runtime_key
                    and candidate.settings.get("max_seq_length") == first.settings.get("max_seq_length")
                    and current_texts + candidate_texts <= max_texts
                    and current_chars + candidate_chars <= max_chars
                )
                if can_join:
                    group.append(candidate)
                    current_texts += candidate_texts
                    current_chars += candidate_chars
                else:
                    deferred.append(candidate)

            self._skipped = deque([*deferred, *skipped])

            await self._run_group(group, current_texts, current_chars)
            # The wait for the next request can take hours: it must not keep the texts and vectors of this batch in memory.
            first = candidate = group = deferred = skipped = None

    def _limits(self) -> tuple[int, int, float]:
        from .genesis_embed_server_globals import current_settings, settings_lock

        with settings_lock:
            settings = dict(current_settings)
        return (
            max(1, int(settings.get("batch_max_texts") or 32)),
            max(256, int(settings.get("batch_max_chars") or 64000)),
            max(0, int(settings.get("batch_wait_time_ms") or 0)) / 1000,
        )

    async def _run_group(self, group: list[EmbedBatchRequest], total_texts: int, total_chars: int) -> None:
        batch_id = f"batch-{uuid.uuid4().hex[:10]}"
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        with batch_state_lock:
            batch_runtime_state.update({
                "queue_size": self.queue_depth(),
                "active_batch_id": batch_id,
                "active_batch_size": total_texts,
                "active_batch_chars": total_chars,
                "active_batch_started_at": started_at,
                "last_error": None,
            })

        all_texts: list[str] = []
        spans: list[tuple[EmbedBatchRequest, int, int]] = []
        cursor = 0
        for request in group:
            all_texts.extend(request.texts)
            next_cursor = cursor + len(request.texts)
            spans.append((request, cursor, next_cursor))
            cursor = next_cursor

        try:
            if all(request.token_counts is not None for request in group):
                counts = [count for request in group for count in request.token_counts]
                combined = await self._encoder(group[0].model_id, all_texts, group[0].settings, counts)
            else:
                combined = await self._encoder(group[0].model_id, all_texts, group[0].settings)
            for request, start, end in spans:
                sliced = EncodeResult(
                    model_id=combined.model_id,
                    dimension=combined.dimension,
                    vectors=combined.vectors[start:end],
                    backend=combined.backend,
                    device=combined.device,
                    device_label=combined.device_label,
                    load_duration_ms=combined.load_duration_ms,
                    encode_duration_ms=combined.encode_duration_ms,
                    total_duration_ms=combined.total_duration_ms,
                    texts_per_second=combined.texts_per_second,
                    input_count=len(request.texts),
                    input_chars=sum(len(text) for text in request.texts),
                )
                if not request.future.done():
                    request.future.set_result(sliced)
            status = "ok"
            error = None
            texts_per_second = combined.texts_per_second
        except Exception as exc:
            status = "error"
            error = g3_debug.describe(exc)  # never the text: it may quote an input
            texts_per_second = None
            for request in group:
                if not request.future.done():
                    request.future.set_exception(exc)
        # An error keeps this frame alive: it must not hold the requests, whose futures hold the error.
        request = group = all_texts = spans = combined = sliced = None

        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        completed_at = datetime.now(timezone.utc).isoformat()
        with batch_state_lock:
            batch_runtime_state.update({
                "queue_size": self.queue_depth(),
                "active_batch_id": None,
                "active_batch_size": 0,
                "active_batch_chars": 0,
                "active_batch_started_at": None,
                "last_batch_completed_at": completed_at,
                "last_batch_duration_ms": duration_ms,
                "last_batch_texts_per_second": texts_per_second,
                "last_error": error,
                "total_batches_processed": batch_runtime_state["total_batches_processed"] + 1,
                "total_texts_processed": batch_runtime_state["total_texts_processed"] + total_texts,
            })
            batch_history.appendleft({
                "batch_id": batch_id,
                "timestamp": completed_at,
                "batch_size": total_texts,
                "char_count": total_chars,
                "duration_ms": duration_ms,
                "texts_per_second": texts_per_second,
                "status": status,
                "error": error,
                "ended": time.monotonic(),
            })
