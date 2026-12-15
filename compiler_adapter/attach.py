"""An external profiler attached to this engine's own rank processes (sonle5/nexus-compiler#643 G36).

nexus-compiler asks for a profile after a timed window, while the engine
keeps decoding: ``POST ATTACH_ROUTE`` with argvs that each name the rank's
process as ``{pid}``. The route writes one request under the control dir.
Every rank's poller thread reads it within ``ATTACH_POLL_SECONDS`` and
starts argv ``rank mod len(argvs)`` once, with ``{pid}`` its own process
id, without blocking its scheduler. The rank ends the tool once the request's duration and
``ATTACH_GRACE_SECONDS`` have passed, and writes what happened. The route
answers with every rank's record. The tool, its options and its files are
the request's: the adapter names no profiler.

A process is attached once: its poller refuses a second request that
attaches (``ATTACH_AGAIN_REFUSED``, runs nothing, keeps serving), since a
second attach hung an engine in G36 trial v6. A request that only reads,
such as a device query, says ``"attaches": false`` and runs every time.

A request may carry ``calls`` instead: each rank calls a function of a
library its own process already loaded, such as a profiler loaded at the
engine's boot, in-process and bounded, and records the int it returns. The
call never loads a library (``RTLD_NOLOAD``) and never attaches. The
library, the function and its args are the request's: the adapter names no
profiler.

No control RPC carries the request. Every control RPC ends in a barrier
across the DP leaders, so one sent while the ranks decode would meet them
mid-forward: the r22 deadlock the hot-reload route pauses for. Every node's
ranks write their progress under the same control dir, so one request
reaches every rank of a multi-node engine.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from . import compat
from .constants import (
    ATTACH_AGAIN_REFUSED,
    ATTACH_GRACE_SECONDS,
    ATTACH_KILL_WAIT_SECONDS,
    ATTACH_MAX_MS,
    ATTACH_POLL_SECONDS,
    ATTACH_ROUTE,
    ATTACH_SCHEMA,
)
from .records import _write_record
from .relay import _acquire_file_lock, _release_file_lock

#: The names an argv may hold, filled in by each rank.
PLACEHOLDERS = ("{pid}", "{output_dir}", "{duration_ms}")
_PLACEHOLDER = re.compile(r"\{[A-Za-z_]+\}")
#: The most of a tool's stdout and stderr each rank keeps.
TAIL_CHARS = 4000


def attach_dir(control_dir: Path) -> Path:
    return Path(control_dir) / "control" / "attach"


def _argv(argv) -> list[str]:
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(arg, str) and arg for arg in argv)
    ):
        raise ValueError("each argv must be a non-empty list of non-empty strings")
    if not any("{pid}" in arg for arg in argv):
        raise ValueError("each argv must name the rank's own process as {pid}")
    unknown = sorted(
        {name for arg in argv for name in _PLACEHOLDER.findall(arg)} - set(PLACEHOLDERS)
    )
    if unknown:
        raise ValueError(
            f"an argv names {', '.join(unknown)}; only "
            f"{', '.join(PLACEHOLDERS)} are filled in"
        )
    return argv


#: The names a call's string args may hold, filled in by each rank.
CALL_PLACEHOLDERS = ("{pid}", "{output_dir}")
_FUNCTION = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _call(call) -> dict:
    """A call: a library the process already loaded, a function of it,
    and its args, each an int or a string that names only
    CALL_PLACEHOLDERS."""
    if not isinstance(call, dict) or set(call) != {"library", "function", "args"}:
        raise ValueError("each call must be {library, function, args}")
    library, function, args = call["library"], call["function"], call["args"]
    if not isinstance(library, str) or not library:
        raise ValueError("a call's library must be a non-empty string")
    if not isinstance(function, str) or not _FUNCTION.fullmatch(function):
        raise ValueError("a call's function must be a C identifier")
    if not isinstance(args, list) or not all(
        isinstance(arg, str) or (isinstance(arg, int) and not isinstance(arg, bool))
        for arg in args
    ):
        raise ValueError("a call's args must be a list of ints and strings")
    unknown = sorted(
        {
            name
            for arg in args
            if isinstance(arg, str)
            for name in _PLACEHOLDER.findall(arg)
        }
        - set(CALL_PLACEHOLDERS)
    )
    if unknown:
        raise ValueError(
            f"a call names {', '.join(unknown)}; only "
            f"{', '.join(CALL_PLACEHOLDERS)} are filled in"
        )
    return {"library": library, "function": function, "args": args}


def parse_attach_request(body) -> dict:
    """The request's argvs (rank k runs argv k mod their count) or calls
    (rank k makes call k mod their count, in-process, never an attach),
    duration, output dir and whether it attaches to the rank's process
    (``attaches``, true unless it says false; false for calls), or
    ValueError naming what is not a bounded attach to the rank's own
    process or call in it."""
    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    if ("argvs" in body) == ("calls" in body):
        raise ValueError("a request carries argvs or calls, one of the two")
    if "calls" in body:
        calls = body["calls"]
        if not isinstance(calls, list) or not calls:
            raise ValueError("calls must be a non-empty list of calls")
        calls = [_call(call) for call in calls]
        if body.get("attaches", False) is not False:
            raise ValueError("a call never attaches")
        body = {**body, "attaches": False}
    argvs = body.get("argvs")
    if "calls" not in body and (not isinstance(argvs, list) or not argvs):
        raise ValueError("argvs must be a non-empty list of argvs")
    argvs = [_argv(argv) for argv in argvs] if "calls" not in body else None
    duration = body.get("duration_ms")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or not 0 < duration <= ATTACH_MAX_MS
    ):
        raise ValueError(f"duration_ms must be an integer from 1 to {ATTACH_MAX_MS}")
    output_dir = body.get("output_dir")
    if (
        not isinstance(output_dir, str)
        or not output_dir.startswith("/")
        or ".." in Path(output_dir).parts
    ):
        raise ValueError("output_dir must be an absolute path without ..")
    attaches = body.get("attaches", True)
    if not isinstance(attaches, bool):
        raise ValueError("attaches must be true or false")
    return {
        **({"calls": calls} if argvs is None else {"argvs": argvs}),
        "duration_ms": duration,
        "output_dir": output_dir,
        "attaches": attaches,
    }


def _tail(path: Path) -> str:
    """The last TAIL_CHARS of a file the tool wrote, or "" for none."""
    try:
        with open(path, "rb") as handle:
            handle.seek(max(0, os.fstat(handle.fileno()).st_size - 4 * TAIL_CHARS))
            return handle.read().decode(errors="replace")[-TAIL_CHARS:]
    except FileNotFoundError:
        return ""


def _record(attempt, rank: int, **values) -> dict:
    """A rank's record with every field of its schema, those not known
    empty: an answer's consumer reads the same fields from a failure."""
    return {
        "schema_version": ATTACH_SCHEMA,
        "attempt": attempt,
        "rank": rank,
        "pid": os.getpid(),
        "argv_index": None,
        "argv": None,
        "output_dir": None,
        "returncode": None,
        "ended": False,
        "seconds": None,
        "stdout": "",
        "stderr": "",
        "error": None,
        **values,
    }


def run_call(
    request: dict,
    control_dir: Path,
    rank: int,
    grace_seconds: float = ATTACH_GRACE_SECONDS,
) -> dict:
    """Make this rank's call of the request (``rank`` mod their count) in
    this process, and write and return the rank's record, its ``returncode``
    the int the function returned.

    The function is one of a library this process already loaded
    (``RTLD_NOLOAD``: a call never loads one). Its int args go as long
    longs, and its strings, placeholders filled, as C strings. It runs in
    a thread bounded by the duration and the grace. A thread can't be
    ended, so a call still running at its bound is left to finish: its
    record says so, and the poller goes on."""
    output_dir = f"{request['output_dir']}/rank-{rank}"
    fill = {"{pid}": str(os.getpid()), "{output_dir}": output_dir}
    index = rank % len(request["calls"])
    call = request["calls"][index]
    args = [
        _PLACEHOLDER.sub(lambda match: fill.get(match.group(0), match.group(0)), arg)
        if isinstance(arg, str)
        else arg
        for arg in call["args"]
    ]
    record = _record(
        request["attempt"],
        rank,
        argv_index=index,
        argv=[call["library"], call["function"], *map(str, args)],
        output_dir=output_dir,
    )
    started, result = time.monotonic(), {}
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        try:
            library = ctypes.CDLL(call["library"], mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        except OSError as error:
            raise OSError(
                f"this process has not loaded {call['library']}: {error}"
            ) from None
        function = getattr(library, call["function"])
        # the call's int (a tool's 0 or negative code): read as a C int, so
        # -1 is -1, never 4294967295 (G36 probe 2)
        function.restype = ctypes.c_int
        function.argtypes = [
            ctypes.c_char_p if isinstance(arg, str) else ctypes.c_longlong
            for arg in args
        ]
        values = [arg.encode() if isinstance(arg, str) else arg for arg in args]

        def run() -> None:
            try:
                result["value"] = function(*values)
            except Exception as error:  # ctypes' own failure, the call's record
                result["error"] = f"{type(error).__name__}: {error}"

        worker = threading.Thread(
            target=run, name=f"compiler-call-rank-{rank}", daemon=True
        )
        worker.start()
        worker.join(request["duration_ms"] / 1000 + grace_seconds)
        if worker.is_alive():
            record.update(ended=True, error="the call did not return within its bound")
        elif "error" in result:
            record["error"] = result["error"]
        else:
            record["returncode"] = int(result["value"])
    except (OSError, AttributeError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
    record["seconds"] = time.monotonic() - started
    _write_record(
        attach_dir(control_dir) / request["attempt"] / f"rank-{rank}.json", record
    )
    return record


def run_attach(
    request: dict,
    control_dir: Path,
    rank: int,
    grace_seconds: float = ATTACH_GRACE_SECONDS,
    kill_wait_seconds: float = ATTACH_KILL_WAIT_SECONDS,
) -> dict:
    """Start this rank's argv of the request (``rank`` mod their count)
    and wait for it, ending it (its whole process group) once the duration
    and the grace have passed; write and return the rank's record. A
    request of calls is :func:`run_call`'s.

    The tool's stdout and stderr go to ``attach.stdout`` and
    ``attach.stderr`` in its output dir, never to pipes back to the rank:
    a profiler attaching to this process stops it while it works, and a
    pipe the stopped rank could not drain would block them both."""
    if "calls" in request:
        return run_call(request, control_dir, rank, grace_seconds)
    output_dir = f"{request['output_dir']}/rank-{rank}"
    fill = {
        "{pid}": str(os.getpid()),
        "{output_dir}": output_dir,
        "{duration_ms}": str(request["duration_ms"]),
    }
    index = rank % len(request["argvs"])
    argv = [
        _PLACEHOLDER.sub(lambda match: fill.get(match.group(0), match.group(0)), arg)
        for arg in request["argvs"][index]
    ]
    record = _record(
        request["attempt"], rank, argv_index=index, argv=argv, output_dir=output_dir
    )
    started = time.monotonic()
    out = Path(output_dir) / "attach.stdout"
    err = Path(output_dir) / "attach.stderr"
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as stdout, open(err, "wb") as stderr:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
        try:
            process.wait(timeout=request["duration_ms"] / 1000 + grace_seconds)
        except subprocess.TimeoutExpired:
            record["ended"] = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:  # its group left at the bound
                pass
            try:
                process.wait(timeout=kill_wait_seconds)
            except subprocess.TimeoutExpired:
                pass
        record["returncode"] = process.returncode
    except OSError as error:
        record["error"] = f"{type(error).__name__}: {error}"
    record.update(stdout=_tail(out), stderr=_tail(err))
    record["seconds"] = time.monotonic() - started
    _write_record(
        attach_dir(control_dir) / request["attempt"] / f"rank-{rank}.json", record
    )
    return record


def start_attach_poller(
    control_dir: Path,
    rank: int,
    *,
    poll_seconds: float = ATTACH_POLL_SECONDS,
    grace_seconds: float = ATTACH_GRACE_SECONDS,
    kill_wait_seconds: float = ATTACH_KILL_WAIT_SECONDS,
    clock=time.time,
) -> threading.Thread:
    """This rank's poller: each request written after it started and not
    yet expired runs once. A request an earlier boot left in the control
    dir predates the poller and never runs. A second request that attaches
    to this process is refused, run never, its record the refusal."""
    started = clock()
    path = attach_dir(control_dir) / "request.json"

    def poll() -> None:
        handled, attached = set(), False
        while True:
            try:
                request = json.loads(path.read_text())
            except (OSError, ValueError):
                request = None
            if (
                isinstance(request, dict)
                and request.get("attempt") not in handled
                and request.get("written_at", 0) >= started
                and clock() < request.get("expires_at", 0)
            ):
                handled.add(request["attempt"])
                attaches = request.get("attaches", True) is not False
                if attaches and attached:
                    _write_record(
                        attach_dir(control_dir)
                        / str(request["attempt"])
                        / f"rank-{rank}.json",
                        _record(request["attempt"], rank, error=ATTACH_AGAIN_REFUSED),
                    )
                    time.sleep(poll_seconds)
                    continue
                attached = attached or attaches
                try:
                    run_attach(
                        request, control_dir, rank, grace_seconds, kill_wait_seconds
                    )
                except Exception as error:  # the poller outlives one bad request
                    _write_record(
                        attach_dir(control_dir)
                        / str(request["attempt"])
                        / f"rank-{rank}.json",
                        _record(
                            request["attempt"],
                            rank,
                            error=f"{type(error).__name__}: {error}",
                        ),
                    )
            time.sleep(poll_seconds)

    thread = threading.Thread(
        target=poll, name=f"compiler-attach-rank-{rank}", daemon=True
    )
    thread.start()
    return thread


async def serve_attach(
    body,
    control_dir: Path,
    ranks: int,
    *,
    grace_seconds: float = ATTACH_GRACE_SECONDS,
    wait_seconds: float = 0.2,
    clock=time.time,
) -> tuple[dict, int]:
    """Write one request and wait for every rank's record: 200 once each
    rank answered (each record holds its tool's exit), 504 naming the ranks
    still silent at the request's expiry, 409 while another attach runs,
    400 for a request that is neither a bounded attach to the rank nor
    bounded calls into a library its process loaded."""
    try:
        parsed = parse_attach_request(body)
    except ValueError as error:
        return {"error": str(error)}, 400
    directory = attach_dir(control_dir)
    try:
        lock = await _acquire_file_lock(directory / "attach.lock", 0)
    except TimeoutError:
        return {"error": "another attach is running"}, 409
    try:
        attempt = uuid.uuid4().hex
        now = clock()
        expires = (
            now + parsed["duration_ms"] / 1000 + grace_seconds + 2 * ATTACH_POLL_SECONDS
        )
        _write_record(
            directory / "request.json",
            {
                "schema_version": ATTACH_SCHEMA,
                "attempt": attempt,
                **parsed,
                "written_at": now,
                "expires_at": expires,
            },
        )
        while True:
            found = {
                rank: directory / attempt / f"rank-{rank}.json" for rank in range(ranks)
            }
            if all(path.exists() for path in found.values()) or clock() > expires:
                break
            await asyncio.sleep(wait_seconds)
        records, missing = [], []
        for rank, path in found.items():  # each file read once: one snapshot
            try:
                records.append(json.loads(path.read_text()))
            except FileNotFoundError:
                missing.append(rank)
        answer = {
            "attempt": attempt,
            "duration_ms": parsed["duration_ms"],
            "ranks": records,
            "missing_ranks": missing,
            "success": len(records) == ranks
            and all(record.get("returncode") == 0 for record in records),
        }
        return answer, 504 if missing else 200
    finally:
        _release_file_lock(lock)


def mount_attach_route(app, control_dir: Path, ranks: int) -> None:
    """Serve ``ATTACH_ROUTE``, admin only, once per app."""
    if getattr(app, "_compiler_attach_mounted", None) == ATTACH_ROUTE:
        return
    Body, ORJSONResponse = compat.fastapi()
    compat.require_admin(ATTACH_ROUTE)

    @app.post(ATTACH_ROUTE)
    async def compiler_attach_profiler(body: Any = Body(None)):
        # Any JSON value reaches the parser, which answers 400 for what is
        # not an attach request; a dict body alone would be FastAPI's 422.
        answer, status = await serve_attach(body, control_dir, ranks)
        return ORJSONResponse(answer, status_code=status)

    app._compiler_attach_mounted = ATTACH_ROUTE
