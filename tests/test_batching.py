"""EmbedBatchManager: how queued requests are grouped into one encode call (fake encoder, no model)."""
from __future__ import annotations

import asyncio
import gc
import time
import weakref

import pytest

from backend import genesis_embed_server_batching as batching
from backend.genesis_embed_server_hardware import RuntimeChoice
from backend.genesis_embed_server_runtime import EncodeResult

# Requests name served models (loaded_models); any other id is refused before it is queued.
M = "google/embeddinggemma-2"
OTHER = "intfloat/multilingual-e5-small"


@pytest.fixture
def manager_factory(monkeypatch, settings):
    from backend import genesis_embed_server_runtime as runtime

    choice = RuntimeChoice(backend="pytorch", device="cpu", device_label="CPU", source="test", detail="test")
    monkeypatch.setattr(runtime, "resolve_runtime_choice", lambda settings: choice)

    def make(encode_seconds: float = 0.0, **values):
        settings(loaded_models=[M, OTHER], **values)
        calls: list[dict] = []

        async def encoder(model_id, texts, request_settings):
            calls.append({"model": model_id, "texts": list(texts), "at": time.perf_counter()})
            await asyncio.sleep(encode_seconds)
            return EncodeResult(
                model_id=model_id, dimension=1, vectors=[[float(len(text))] for text in texts], backend="pytorch",
                device="cpu", device_label="CPU", load_duration_ms=0.0, encode_duration_ms=1.0, total_duration_ms=1.0,
                texts_per_second=1.0, input_count=len(texts), input_chars=sum(len(text) for text in texts),
            )

        return batching.EmbedBatchManager(encoder), calls

    return make


def _run(coroutine):
    return asyncio.run(coroutine)


def test_requests_that_waited_behind_a_batch_run_without_a_second_window(manager_factory):
    manager, calls = manager_factory(encode_seconds=0.3, batch_wait_time_ms=200, batch_max_texts=2)

    async def scenario():
        await manager.start()
        started = time.perf_counter()
        # a+b fill the first batch at once; c and d arrive while it encodes and wait longer than the window.
        results = await asyncio.gather(*(manager.enqueue(M, [name], {}) for name in ("a", "bb", "ccc", "dddd")))
        elapsed = time.perf_counter() - started
        await manager.stop()
        return results, elapsed

    results, elapsed = _run(scenario())
    assert [call["texts"] for call in calls] == [["a", "bb"], ["ccc", "dddd"]]
    assert [result.vectors for result in results] == [[[1.0]], [[2.0]], [[3.0]], [[4.0]]]
    # The second batch starts when the first ends (2 x 0.3 s), with no further 0.2 s window in front of it.
    assert calls[1]["at"] - calls[0]["at"] < 0.45
    assert elapsed < 0.75


def test_backlog_is_taken_without_waiting_even_when_the_window_is_over(manager_factory):
    manager, calls = manager_factory(encode_seconds=0.15, batch_wait_time_ms=20, batch_max_texts=8)

    async def scenario():
        await manager.start()
        first = asyncio.create_task(manager.enqueue(M, ["first"], {}))
        await asyncio.sleep(0.06)  # first batch is encoding
        rest = [asyncio.create_task(manager.enqueue(M, [f"t{index}"], {})) for index in range(5)]
        await asyncio.gather(first, *rest)
        await manager.stop()

    _run(scenario())
    # All five waited longer than the 20 ms window behind the first batch and still share one batch.
    assert [len(call["texts"]) for call in calls] == [1, 5]


def test_idle_request_still_waits_the_window_for_company(manager_factory):
    manager, calls = manager_factory(batch_wait_time_ms=150, batch_max_texts=8)

    async def scenario():
        await manager.start()
        first = asyncio.create_task(manager.enqueue(M, ["a"], {}))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(manager.enqueue(M, ["b"], {}))
        await asyncio.gather(first, second)
        await manager.stop()

    _run(scenario())
    assert [call["texts"] for call in calls] == [["a", "b"]]


def test_skipped_request_keeps_its_turn(manager_factory):
    manager, calls = manager_factory(encode_seconds=0.05, batch_wait_time_ms=0, batch_max_texts=4)

    async def scenario():
        await manager.start()
        blocker = asyncio.create_task(manager.enqueue(M, ["x"], {}))
        await asyncio.sleep(0.01)
        # Queued behind the running batch: small, big (does not fit next to "small" + "s2"), then more small ones.
        tasks = [
            asyncio.create_task(manager.enqueue(M, texts, {}))
            for texts in (["s1", "s1"], ["big"] * 3, ["s2"], ["s3"], ["s4"], ["s5"])
        ]
        await asyncio.gather(blocker, *tasks)
        depth = manager.queue_depth()
        await manager.stop()
        return depth

    assert _run(scenario()) == 0
    assert [call["texts"] for call in calls] == [
        ["x"],
        ["s1", "s1", "s2", "s3"],  # "big" is skipped, later small requests fill the batch
        ["big", "big", "big", "s4"],  # and it runs first in the next batch, before requests that came after it
        ["s5"],
    ]


def test_other_model_is_not_merged_and_runs_next(manager_factory):
    manager, calls = manager_factory(encode_seconds=0.03, batch_wait_time_ms=0, batch_max_texts=8)

    async def scenario():
        await manager.start()
        blocker = asyncio.create_task(manager.enqueue(M, ["x"], {}))
        await asyncio.sleep(0.01)
        tasks = [asyncio.create_task(manager.enqueue(model, [text], {})) for model, text in ((M, "a"), (OTHER, "b"), (M, "c"))]
        await asyncio.gather(blocker, *tasks)
        await manager.stop()

    _run(scenario())
    assert [(call["model"], call["texts"]) for call in calls] == [(M, ["x"]), (M, ["a", "c"]), (OTHER, ["b"])]


def test_token_counts_of_merged_requests_reach_the_encoder_in_text_order(manager_factory):
    manager, _ = manager_factory(batch_wait_time_ms=100, batch_max_texts=8)
    seen: list = []

    async def encoder(model_id, texts, request_settings, token_counts=None):
        seen.append((list(texts), token_counts))
        return EncodeResult(
            model_id=model_id, dimension=1, vectors=[[0.0] for _ in texts], backend="pytorch", device="cpu",
            device_label="CPU", load_duration_ms=0.0, encode_duration_ms=1.0, total_duration_ms=1.0,
            texts_per_second=1.0, input_count=len(texts), input_chars=0,
        )

    manager._encoder = encoder

    async def scenario():
        await manager.start()
        await asyncio.gather(manager.enqueue(M, ["a", "b"], {}, [3, 4]), manager.enqueue(M, ["c"], {}, [5]))
        # One request without counts (a truncating one): the batch is encoded without counts.
        await asyncio.gather(manager.enqueue(M, ["d"], {}, [6]), manager.enqueue(M, ["e"], {}))
        await manager.stop()

    _run(scenario())
    assert seen == [(["a", "b", "c"], [3, 4, 5]), (["d", "e"], None)]


@pytest.mark.parametrize("fails", [False, True])
def test_waiting_worker_keeps_nothing_of_the_last_batch(manager_factory, fails):
    """The worker waits for the next request without a time limit, over night too."""
    manager, _calls = manager_factory(batch_wait_time_ms=50, batch_max_texts=8)
    encode = manager._encoder
    kept: list[weakref.ref] = []

    async def encoder(*args):
        if fails:
            raise RuntimeError("made-up")
        return await encode(*args)

    class Texts(list):
        """A list that a weak reference can point to."""

    async def ask(name):
        texts = Texts([name])
        kept.append(weakref.ref(texts))
        try:
            await manager.enqueue(M, texts, {})
        except RuntimeError:
            assert fails

    async def scenario():
        manager._encoder = encoder
        await manager.start()
        await asyncio.gather(ask("a"), ask("bb"))
        await asyncio.sleep(0.1)
        left = [ref() for ref in kept]
        await manager.stop()
        return left

    gc.disable()  # free at once, not when Python cleans up some time
    try:
        assert _run(scenario()) == [None, None]
    finally:
        gc.enable()
