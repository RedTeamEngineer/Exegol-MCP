import asyncio
from typing import Coroutine, TypeVar

T = TypeVar("T")


async def run_in_thread(coro: Coroutine[None, None, T]) -> T:
    """
    Run a coroutine that is actually fully synchronous under the hood (e.g.
    ExegolContainer.exec_raw(), which wraps a blocking docker-py exec_run() call in an
    `async def` without ever yielding control back to the event loop) inside a dedicated
    worker thread, using its own event loop.

    Why this is needed: FastMCP/uvicorn runs a single asyncio event loop that services every
    connected MCP client and every tool call. `ExegolContainer.exec_raw()` is declared
    `async def`, but its body never awaits anything async-native - it directly calls
    docker-py's synchronous `Container.exec_run(...)`, which has no timeout and blocks until
    the executed process exits. Simply `await`-ing it therefore blocks the *entire* server for
    the full duration of the container command: every other concurrent MCP request (including
    trivial ones) freezes until it returns, which surfaces to clients as intermittent timeouts
    or dropped connections that appear unrelated to the command actually running.

    `asyncio.to_thread` cannot be pointed at `exec_raw(...)` directly because it expects a
    plain callable, not a coroutine object - hence wrapping with `asyncio.run` so the
    coroutine is fully driven (via its own event loop) inside the worker thread.

    Note: this mirrors the pattern the `exegol` SDK's own TaskManager already uses internally
    (`exegol.manager.TaskManager.__coro_to_thread`) for the same class of problem
    (a coroutine that is secretly blocking).

    Args:
        coro: A coroutine object (e.g. `container.exec_raw(command)`) to run in a worker
              thread instead of on the caller's event loop.
    Returns:
        Whatever the coroutine returns.
    Raises:
        Whatever the coroutine raises - exceptions propagate unchanged.
    """
    return await asyncio.to_thread(asyncio.run, coro)
