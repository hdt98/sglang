"""One rank's hot reload: swap, recapture, restore."""

from __future__ import annotations

import contextlib
import functools
import os
import signal
import threading
import time
from pathlib import Path
from typing import Callable

from . import compat
from .constants import (
    ACTIVE_JOB_ENV,
    BASELINE_FORWARD_ATTR,
    LOAD_DEADLINE_S,
    MODULES_ENV,
    RECAPTURE_SCHEMA,
    SCHEMA_VERSION,
    TRANSACTION_SCHEMA,
)
from .errors import Refused
from .forward import (
    _boot_state,
    _exec_forward,
    _forward_installed,
    _forward_model,
    _forward_swap_active,
    _prepare_forward,
    _restore_forward,
    _return_to,
    _stock_forward,
    _swap_forward,
    _take_teardown,
)
from .graphs import _graph_ids, _recapture_engine, _resolve_recapture_roles
from .kv_pool import _assert_kv_pools_preserved, kv_pool_snapshot
from .process_state import (
    check_layout,
    check_restored,
    drift,
    fingerprint,
    take_reference,
)
from .records import (
    _note,
    _recapture_group_failures,
    _transaction_group_failures,
    _write_record,
)
from .stop import DEFAULT_STOP_DEADLINE_S, _stop_confirmed


def _device_memory() -> dict:
    """This rank's free and total device memory in bytes, as
    ``torch.cuda.mem_get_info()`` reads it (nexus-compiler#722): recorded
    around each recapture, so a leak across reloads shows as a trend;
    never judged. A failed read is named, never raised."""
    try:
        free, total = compat.torch().cuda.mem_get_info()
    except Exception as error:
        return {"error": repr(error)}
    return {"free": free, "total": total}


@contextlib.contextmanager
def _deadline(seconds: float):
    """Raise ``TimeoutError`` in this rank's main thread once ``seconds``
    pass (``SIGALRM``; nexus-compiler#722, after sgl-project/sglang#53817's
    ``build_timeout_s``). A signal interrupts only Python code, and only
    on the main thread, where the scheduler runs a control request:
    elsewhere nothing is bounded."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def expired(signum, frame):
        raise TimeoutError(f"loading the candidate took longer than {seconds:g} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _run_teardown(teardown, record: dict) -> None:
    """Run a candidate's ``teardown()``, which undoes what the restore's
    walk does not reach (nexus-compiler#722), and record it; one that
    raises is raised again, named."""
    started = time.perf_counter()
    error = None
    try:
        teardown()
    except BaseException as caught:
        error = caught
    record["teardown"] = {
        "seconds": time.perf_counter() - started,
        "error": None if error is None else repr(error),
    }
    if error is not None:
        raise RuntimeError(
            f"teardown() raised: {type(error).__name__}: {error}"
        ) from error


def hot_reload(
    scheduler,
    *,
    job: str,
    attempt: str,
    output_dir,
    allowed: tuple[str, ...],
    rank: int,
    gather: Callable[[object], list],
    stop_engine: Callable[[], None],
    forward: str | None = None,
    forward_sha256: str | None = None,
    stock_forward: bool = False,
    restore: bool = False,
    recapture_roles: tuple[str, ...] | None = None,
    leader_rank: int = 0,
    leader_count: int = 1,
    tp_rank: int | None = None,
    attn_tp_rank: int | None = None,
    stop_pid: int | None = None,
    stop_deadline_seconds: float = DEFAULT_STOP_DEADLINE_S,
    topology: dict | None = None,
    pre_error: BaseException | None = None,
    _write: Callable[[object, dict], None] | None = None,
    _alive: Callable[[], bool] | None = None,
    _escalate: Callable[[], None] | None = None,
    _kill: Callable[[int, int], None] | None = None,
) -> dict:
    """Swap ``model.forward`` on every rank together, then recapture.

    ``gather`` returns every rank's value; ranks call it in the same
    order. Raises on this rank when any rank refused or failed, after
    every rank has undone its swap. Stops the engine when recapture
    fails, since half-recaptured graphs cannot be undone.

    ``stock_forward`` installs the loaded model class's own forward as the
    candidate (see :func:`_stock_forward`); ``restore`` puts the boot
    forward back. A failed recapture writes its record before it stops,
    and the stop is confirmed rather than assumed; see
    :func:`_stop_confirmed`. Each recapture records this rank's free
    device memory before and after it (nexus-compiler#722).

    A candidate file's ``teardown()`` runs before the restore's walk, and
    before the undo's when a candidate whose file ran is refused
    (nexus-compiler#722). One that raised, or one that ran in a restore
    the rank group then failed, leaves ``teardown_left`` in the record:
    neither forward serves as it was, which the route answers untrusted.

    ``pre_error`` is a failure from before this call (the RPC record, the
    wait for the launched forward). It fails the prepare stage through the
    same gathers as any other refusal, so this rank's peers are never left
    waiting in a gather it skipped.
    """
    record = {
        "schema_version": SCHEMA_VERSION,
        "job": job,
        "attempt": attempt,
        "rank": rank,
        "pid": os.getpid(),
        "modules": {},
        "adopted": {},
        "forward": None,
        "recapture_roles": [],
        "recaptured": [],
        "leader_rank": leader_rank,
        "leader_count": leader_count,
        "tp_rank": rank if tp_rank is None else tp_rank,
        "attn_tp_rank": (rank - leader_rank if attn_tp_rank is None else attn_tp_rank),
        "topology": topology or {"kind": "single_rank"},
        "seconds": {},
    }
    path = Path(output_dir) / job / attempt / f"rank-{rank}.json"
    recapture_failed = False
    write = _write_record if _write is None else _write
    forward_restore = restore and _forward_swap_active(scheduler)
    if restore and not forward_restore:
        # Nothing was swapped since boot, so the engine already serves its
        # baseline. Every rank decides alike from its own model, so no rank
        # enters a collective the others skip.
        if pre_error is not None:
            raise pre_error
        record.update(
            status="reloaded",
            restore=True,
            baseline=True,
            seconds={"swap": 0.0, "recapture": 0.0, "recapture_by_role": {}},
        )
        os.environ[ACTIVE_JOB_ENV] = job
        write(path, record)
        return record

    forward_prepared = None

    def expected_forward(stage: str):
        installed = (
            None
            if stage == "prepare"
            else True
            if forward_prepared is not None
            else False
            if forward_restore
            else None
        )
        digest = None if forward_prepared is None else forward_prepared["sha256"]
        return installed, digest

    def agree(stage: str, roles: tuple[str, ...], error: BaseException | None) -> list:
        if error is not None:
            record[f"{stage}_error"] = repr(error)
            write(path, record)
        statuses = gather(
            {
                "schema_version": TRANSACTION_SCHEMA,
                "stage": stage,
                "rank": rank,
                "leader_rank": leader_rank,
                "leader_count": leader_count,
                "recapture_roles": list(roles),
                "topology": record["topology"],
                "error": None if error is None else repr(error),
                "forward_installed": _forward_installed(scheduler),
                "forward_sha256": (
                    None
                    if record.get("forward") is None
                    else record["forward"].get("sha256")
                ),
            }
        )
        installed, digest = expected_forward(stage)
        failed = _transaction_group_failures(
            statuses,
            stage=stage,
            topology=record["topology"],
            recapture_roles=roles,
            leader_count=leader_count,
            forward_installed=installed,
            forward_sha256=digest,
        )
        record[f"{stage}_group"] = statuses
        if failed:
            record.update(status=f"{stage} failed", ranks_failed=failed)
            raise RuntimeError(f"{stage} failed on ranks {failed}")
        return statuses

    roles = ()
    try:
        if pre_error is not None:
            raise pre_error
        roles = _resolve_recapture_roles(scheduler, recapture_roles)
        record["recapture_roles"] = list(roles)
        if (forward is not None or stock_forward) and not allowed:
            raise Refused(
                f"forward swaps require {MODULES_ENV} to opt in with at "
                "least one module prefix"
            )
        forward_prepared = (
            _stock_forward(_forward_model(scheduler))
            if stock_forward
            else None
            if forward is None
            else _prepare_forward(output_dir, forward, forward_sha256)
        )
        error = None
    except Exception as caught:
        error = caught
    if error is None and forward_prepared is not None:
        record["forward"] = {key: forward_prepared[key] for key in ("path", "sha256")}
    record["restore"] = restore
    try:
        agree("prepare", roles, error)
        started = time.perf_counter()
        undo, error, reference = [], None, None
        try:
            if forward_prepared is not None:
                model = _forward_model(scheduler)
                boot = _boot_state(model)
                undo.append(functools.partial(_return_to, boot))
                reference = take_reference(model, undo)
                if stock_forward:
                    candidate, teardown = forward_prepared["candidate"], None
                else:
                    # The file's top-level code, under the load deadline.
                    loading, namespace = time.perf_counter(), {}
                    try:
                        with _deadline(LOAD_DEADLINE_S):
                            candidate, teardown = _exec_forward(
                                forward_prepared,
                                job=job,
                                attempt=attempt,
                                rank=rank,
                                namespace=namespace,
                            )
                    finally:
                        record["load"] = {
                            "bound_seconds": LOAD_DEADLINE_S,
                            "seconds": time.perf_counter() - loading,
                        }
                        # Refused from here on, even by its own code past
                        # the teardown() it defined (#49 review round 2),
                        # the file's teardown runs before the undo walks
                        # the boot state back.
                        defined = namespace.get("teardown")
                        if callable(defined):
                            undo.append(
                                functools.partial(_run_teardown, defined, record)
                            )
                _swap_forward(model, candidate, undo, boot, teardown)
                record["forward"]["installed"] = True
                check_layout(model, reference)
            elif forward_restore:
                model = _forward_model(scheduler)
                teardown = _take_teardown(model)
                if teardown is not None:
                    _run_teardown(teardown, record)
                returned = _restore_forward(model, undo)
                changed, kept = returned or (None, None)
                record["forward"] = {
                    "restored": True,
                    "baseline_forward_attr": BASELINE_FORWARD_ATTR,
                    "boot_state_returned": changed,
                    "boot_state_kept": kept,
                }
                checked = check_restored(model, undo)
                reference, process_kept = checked or (None, None)
                record["forward"]["process_state_kept"] = process_kept
        except BaseException as caught:
            error = caught

        def unwind(failure: BaseException) -> None:
            """Undo this rank's swap, then name what the undo could not put
            back: torch state, or what a candidate's teardown() left."""
            for step in reversed(undo):
                try:
                    step()
                except BaseException as undo_error:
                    _note(failure, f"undo failed: {undo_error!r}")
            if forward_prepared is not None and reference is not None:
                # The undo returns the boot state, not torch's flags or a
                # parameter the candidate's file moved; name what it left.
                try:
                    left, _ = drift(reference, fingerprint(model))
                except Exception as unreadable:
                    left = [f"unreadable: {unreadable!r}"]
                if left:
                    record["process_state_left"] = left
                    _note(failure, f"process state left: {left}")
            torn = record.get("teardown")
            if torn is not None and (torn["error"] is not None or forward_restore):
                record["teardown_left"] = (
                    f"teardown() raised: {torn['error']}"
                    if torn["error"] is not None
                    else "teardown() ran, so the candidate cannot serve again"
                )
                _note(failure, record["teardown_left"])

        try:
            agree("swap", roles, error)
        except BaseException as caught:
            unwind(caught)
            raise
        swapped = time.perf_counter()
        role_seconds = {}
        kv_pools_before = None

        def recapture(into: dict, installed, digest, again: bool = False) -> dict:
            """Recapture ``roles`` (``again``: once more, after a failed
            recapture), check the KV pools against the first recapture's
            and the layout against the reference, and gather the rank
            group's reports into ``into``; returns the group's failures."""
            nonlocal kv_pools_before
            graphs_before = _graph_ids(scheduler)
            try:
                if kv_pools_before is None:
                    kv_pools_before = kv_pool_snapshot(scheduler)
                recaptured, phases = _recapture_engine(
                    scheduler,
                    record["topology"],
                    roles,
                    role_seconds={} if again else role_seconds,
                    again=again,
                )
                kv_pools_after = kv_pool_snapshot(scheduler)
                into["kv_pools"] = {"before": kv_pools_before, "after": kv_pools_after}
                _assert_kv_pools_preserved(kv_pools_before, kv_pools_after)
                if reference is not None:
                    check_layout(_forward_model(scheduler), reference)
                into["recaptured"] = recaptured
                into["recapture_phases"] = phases
                graphs_after = _graph_ids(scheduler)
                recapture_error = None
            except BaseException as caught:
                # Kept as text: the error's frames hold what the failed
                # capture built, which a recapture after it must let go.
                recapture_error = repr(caught)
                graphs_after = None
            statuses = gather(
                {
                    "schema_version": RECAPTURE_SCHEMA,
                    "rank": rank,
                    "topology": record["topology"],
                    "recapture_roles": list(roles),
                    "recaptured": into.get("recaptured", []),
                    "error": recapture_error,
                    "graphs_before": graphs_before,
                    "graphs_after": graphs_after,
                    "forward_installed": _forward_installed(scheduler),
                    "forward_sha256": (
                        None
                        if record.get("forward") is None
                        else record["forward"].get("sha256")
                    ),
                }
            )
            into["recapture_group"] = statuses
            return _recapture_group_failures(
                statuses,
                record["topology"],
                recapture_roles=roles,
                forward_installed=installed,
                forward_sha256=digest,
            )

        memory = record["device_memory"] = {"before": _device_memory()}
        group_failures = recapture(record, *expected_forward("recapture"))
        memory["after"] = _device_memory()
        stopping = "recapture failed; engine stopped"
        if (
            group_failures
            and forward_prepared is not None
            and set(roles) <= {"target_decode", "target_verify"}
        ):
            # nexus-compiler#722: a load whose decode or verify recapture
            # failed goes back to the previous forward on every rank, which
            # is captured again, and the candidate is refused; only a
            # rollback that fails stops the engine. A prefill recapture has
            # no safe retry yet (sgl-project/sglang#56483), so it stops.
            record.update(reason=repr(group_failures), ranks_failed=group_failures)
            failure = RuntimeError(
                f"recapture failed on the rank group: {group_failures}"
            )
            unwind(failure)
            record["forward"]["installed"] = False
            memory["failed"] = memory.pop("after")
            rollback = record["rollback"] = {"recaptured": []}
            rolled = time.perf_counter()
            group_failures = recapture(rollback, False, None, again=True)
            rollback["seconds"] = time.perf_counter() - rolled
            memory["after"] = _device_memory()
            if not group_failures:
                record["status"] = "recapture failed; rolled back"
                _note(failure, "rolled back: the previous forward serves")
                raise failure
            stopping = "recapture and its rollback failed; engine stopped"
        if group_failures:
            record.update(
                status=stopping,
                reason=repr(group_failures),
                ranks_failed=group_failures,
            )
            recapture_failed = True
            failure = RuntimeError(f"{stopping}: {group_failures}")
            # Written before the stop: the stop signals the process that
            # owns this one, so a record left until ``finally`` races the
            # teardown it describes.
            try:
                write(path, record)
            except Exception as write_error:
                _note(failure, f"record write failed: {write_error!r}")
            # Every rank writes before any rank stops the parent they share.
            try:
                gather({"stage": "recapture_failed", "rank": rank})
            except BaseException as barrier_error:
                _note(failure, f"pre-stop barrier failed: {barrier_error!r}")
            record["stop"] = _stop_confirmed(
                stop_engine,
                pid=stop_pid,
                deadline_seconds=stop_deadline_seconds,
                alive=_alive,
                escalate=_escalate,
                kill=_kill,
            )
            if not record["stop"]["confirmed"]:
                _note(failure, f"engine stop was not confirmed: {record['stop']!r}")
            try:
                write(path, record)
            except Exception as write_error:
                _note(failure, f"record write failed: {write_error!r}")
            raise failure
        record["seconds"] = {
            "swap": swapped - started,
            "recapture": time.perf_counter() - swapped,
            "recapture_by_role": role_seconds,
        }
        os.environ[ACTIVE_JOB_ENV] = job
        record["status"] = "reloaded"
        return record
    finally:
        if not recapture_failed:
            write(path, record)
