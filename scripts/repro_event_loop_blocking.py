#!/usr/bin/env python3
"""
Deterministic repro for the exegol-mcp event-loop-blocking bug (blocking ``exec_raw``).

Background
----------
``ExegolContainer.exec_raw()`` (in the ``exegol`` SDK) is declared ``async def`` but calls
docker-py's *synchronous* ``exec_run()`` without offloading it. ``exegol-mcp`` is a single
FastMCP/uvicorn event loop, so one container command blocks the entire server for its whole
duration -- every other request queued behind it (even a trivial ``echo``) hangs until it
returns.

What this script does
---------------------
Through the *live* exegol-mcp server, it fires a slow container command (``sleep N``)
concurrently with a trivial ``echo`` and measures how long the ``echo`` takes to come back:

* Fork (``run_in_thread``)  -> echo returns in well under a second (loop stays free).
* Stock 1.0.0              -> echo is blocked behind the sleep and only returns after ~N
                              seconds (or times out), proving the single event loop was frozen.

Run it once against each build (swap with ``pipx install ...`` + restart the server) and
compare the reported echo latency. The delta is the proof.

Usage
-----
    python scripts/repro_event_loop_blocking.py [--sleep 20] [--container htb]

URL + token are auto-sourced from ``exegol-mcp --print-config`` if not supplied via
``--url`` / ``--token`` or the ``EXEGOL_MCP_URL`` / ``EXEGOL_MCP_TOKEN`` env vars. The token
is never printed.

Requires the ``mcp`` client library (a dependency of exegol-mcp itself), e.g. run with the
pipx venv interpreter:
    ~/.local/share/pipx/venvs/exegol-mcp/bin/python scripts/repro_event_loop_blocking.py
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import re
import subprocess
import sys
import time

try:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
except Exception as exc:  # pragma: no cover - env guard
    sys.exit(
        f"error: could not import the mcp client library ({exc!r}).\n"
        "Run this with an interpreter that has exegol-mcp's deps, e.g.\n"
        "  ~/.local/share/pipx/venvs/exegol-mcp/bin/python "
        "scripts/repro_event_loop_blocking.py"
    )

TOOL = "execute_command_in_container"
# The concurrent echo is judged relative to a warm baseline echo (measured with no load),
# so the verdict is robust to however long a plain `docker exec` round-trip takes on this host.
NON_BLOCKING_ABS_FLOOR = 3.0  # absolute grace on top of the baseline-derived ceiling


def detect_installed_build() -> str:
    """Best-effort: is the *installed* exegol_mcp the patched fork or stock?"""
    spec = importlib.util.find_spec("exegol_mcp")
    if not spec or not spec.origin:
        return "unknown (exegol_mcp not importable from this interpreter)"
    pkg_dir = os.path.dirname(spec.origin)
    marker = os.path.join(pkg_dir, "utils", "async_utils.py")
    if os.path.isfile(marker):
        try:
            if "run_in_thread" in open(marker, encoding="utf-8").read():
                return "FORK (utils/async_utils.py::run_in_thread present)"
        except OSError:
            pass
    return "STOCK (no utils/async_utils.py::run_in_thread)"


def source_config(url: str | None, token: str | None) -> tuple[str, str]:
    url = url or os.environ.get("EXEGOL_MCP_URL")
    token = token or os.environ.get("EXEGOL_MCP_TOKEN")
    if url and token:
        return url, token
    try:
        out = subprocess.run(
            ["exegol-mcp", "--print-config"],
            capture_output=True, text=True, timeout=20,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"error: could not run 'exegol-mcp --print-config' to source config: {exc}")
    if not url:
        m = re.search(r'"url"\s*:\s*"([^"]+)"', out)
        url = m.group(1) if m else None
    if not token:
        m = re.search(r"Bearer\s+([A-Za-z0-9._\-]+)", out)
        token = m.group(1) if m else None
    if not url or not token:
        sys.exit(
            "error: could not parse url/token from 'exegol-mcp --print-config'. "
            "Pass --url and --token explicitly (or set EXEGOL_MCP_URL / EXEGOL_MCP_TOKEN)."
        )
    return url, token


async def timed_call(session: ClientSession, command: str, container: str) -> tuple[float, object]:
    t0 = time.monotonic()
    result = await session.call_tool(TOOL, {"container_name": container, "command": command})
    return time.monotonic() - t0, result


async def run(url: str, token: str, container: str, sleep_s: int) -> int:
    headers = {"Authorization": f"Bearer {token}"}
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 0) warm up the connection/exec path, then measure a baseline echo under NO load
            await timed_call(session, "echo warmup", container)
            base_dt, _ = await timed_call(session, "echo baseline", container)
            print(f"[*] baseline echo latency (no load): {base_dt:.2f} s")

            # 1) launch the slow command and let it get in-flight on the server
            slow = asyncio.create_task(
                timed_call(session, f"sleep {sleep_s}; echo slow_done", container)
            )
            await asyncio.sleep(1.0)

            # 2) time a trivial echo issued while the slow command is still running
            print(f"[*] slow 'sleep {sleep_s}' in flight; timing a concurrent 'echo probe' ...")
            try:
                echo_dt, _ = await timed_call(session, "echo probe", container)
            except Exception as exc:  # noqa: BLE001 - report client-side timeout as blocking
                echo_dt = float("inf")
                print(f"[!] echo call raised before returning: {exc!r}")

            # 3) clean up the slow task before leaving the session context.
            # NOTE: asyncio.CancelledError is a BaseException (not Exception), so it must
            # be swallowed via gather(return_exceptions=True) -- a bare `except Exception`
            # around `await slow` would let it escape and crash session teardown.
            slow.cancel()
            await asyncio.gather(slow, return_exceptions=True)

    # Ceiling for "non-blocking": the baseline round-trip, doubled, plus an absolute grace.
    # Self-calibrating so a slow docker-exec host doesn't produce a false FAIL.
    ceiling = base_dt * 2 + NON_BLOCKING_ABS_FLOOR
    print()
    print(f"    baseline echo (no load) : {base_dt:.2f} s")
    print(f"    concurrent echo latency : {echo_dt:.2f} s")
    print(f"    slow command duration   : {sleep_s} s")
    print(f"    non-blocking ceiling    : {ceiling:.2f} s  (baseline*2 + {NON_BLOCKING_ABS_FLOOR})")
    print()
    if echo_dt <= ceiling:
        print("[PASS] concurrent echo returned at ~baseline speed while the slow command ran ->")
        print("       the event loop stayed free. This is the patched-fork behavior.")
        return 0
    if echo_dt >= sleep_s * 0.5:
        print("[FAIL] concurrent echo was blocked for ~the slow command's duration ->")
        print("       the single event loop was frozen. This is the stock-1.0.0 bug.")
        return 1
    print("[INCONCLUSIVE] echo latency sits between the thresholds; re-run, and/or")
    print("               increase --sleep for a cleaner separation.")
    return 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sleep", type=int, default=20, help="slow-command duration in seconds (default: 20)")
    ap.add_argument("--container", default=os.environ.get("EXEGOL_MCP_CONTAINER", "htb"),
                    help="target Exegol container name (default: htb)")
    ap.add_argument("--url", default=None, help="MCP server URL (default: auto from --print-config)")
    ap.add_argument("--token", default=None, help="Bearer token (default: auto from --print-config; never printed)")
    args = ap.parse_args()

    print(f"[*] installed exegol_mcp build looks like: {detect_installed_build()}")
    url, token = source_config(args.url, args.token)
    print(f"[*] server: {url}  container: {args.container}  slow: {args.sleep}s")
    try:
        return asyncio.run(run(url, token, args.container, args.sleep))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
