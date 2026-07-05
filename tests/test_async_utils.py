import asyncio
import time

import pytest

from exegol_mcp.utils.async_utils import run_in_thread


async def _fake_exec_raw(sleep_seconds: float) -> str:
    """
    Simulates ExegolContainer.exec_raw(): an `async def` function whose body never
    actually awaits anything and instead performs blocking, synchronous work
    (docker-py's real exec_run() has no timeout and blocks the calling thread for the
    full duration of the container command; time.sleep() reproduces that property for
    a unit test without needing a real Docker daemon).
    """
    time.sleep(sleep_seconds)
    return "done"


async def _fake_exec_raw_raises() -> None:
    time.sleep(0.05)
    raise RuntimeError("simulated container exec failure")


@pytest.mark.anyio
async def test_run_in_thread_does_not_block_the_event_loop():
    """
    Regression test for the bug this module fixes.

    Without run_in_thread, `await container.exec_raw(command)` blocks the caller's
    event loop for the full duration of the (secretly synchronous) call, so nothing
    else scheduled on that loop can make progress until it returns. This test proves
    the opposite: a lightweight concurrent coroutine keeps making progress *while* a
    slow "exec" is in flight via run_in_thread.

    This test fails if `run_in_thread` is replaced with a plain `await coro`.
    """
    tick_count = 0
    stop = False

    async def ticker():
        nonlocal tick_count
        while not stop:
            tick_count += 1
            await asyncio.sleep(0.01)

    ticker_task = asyncio.create_task(ticker())

    # Simulate a slow container command (e.g. a long-running scan) taking ~0.3s.
    result = await run_in_thread(_fake_exec_raw(0.3))

    stop = True
    await ticker_task

    assert result == "done"
    # At ~0.01s per tick over ~0.3s, we expect on the order of ~20-30 ticks.
    # A loose lower bound is enough to prove the loop was not frozen; if the event
    # loop had been blocked for the full 0.3s (the pre-fix behavior), tick_count
    # would be 0 or 1 at most.
    assert tick_count >= 5, (
        f"Expected the event loop to keep making progress while the simulated "
        f"container command was in flight, but only {tick_count} ticks occurred. "
        f"This suggests the call is blocking the event loop again."
    )


@pytest.mark.anyio
async def test_run_in_thread_returns_the_coroutine_result():
    result = await run_in_thread(_fake_exec_raw(0.01))
    assert result == "done"


@pytest.mark.anyio
async def test_run_in_thread_propagates_exceptions():
    with pytest.raises(RuntimeError, match="simulated container exec failure"):
        await run_in_thread(_fake_exec_raw_raises())
