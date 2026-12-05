"""Where a unit's model extraction stopped when it failed (A3 failure-class record).

The entity and fact phases count failed units (failed_units) without saying where they failed: on the unit's first
model call, on a later call of the same unit (the doubled retry after a truncated reply, the table recovery prompt, a
gleaning round, the "anything left?" question, the next part or half of a split unit), or elsewhere (post-processing,
writing the result to the state database). A unit that fails after one of its calls returned throws that output away
as well, and nothing said how much.

The build runs each unit inside tracing(); the extractors note the step they are on and the output the unit holds so
far; the build classifies the failed units from that and keeps the counts in the phase stats. Recording only: what
happens to a failed unit (the failure threshold, keeping or dropping partial output, retries) is unchanged. Outside
tracing() every call here does nothing.
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Iterable, Iterator

FIRST_CALL = "first_call"        # no model call of the unit had returned
FOLLOWUP_CALL = "followup_call"  # a call had returned; what the unit held is lost with it
OTHER = "other"                  # every call had returned: post-processing or writing the result failed
CLASSES = (FIRST_CALL, FOLLOWUP_CALL, OTHER)
NO_CALL_STEPS = ("postprocess", "save")
SAMPLE = 50

_current: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("graph_unit_trace", default=None)


@contextlib.contextmanager
def tracing(trace: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Note the progress of the unit extracted inside the block into trace (one dict per unit); the trace also keeps
    how the block ended -- done, or the exception it raised (in memory only), so a phase cut short at once (a
    circuit breaker) can still tell its failed units from the ones it cut off."""
    token = _current.set(trace)
    try:
        yield trace
        trace["done"] = True
    except BaseException as exc:
        trace["error"] = exc
        raise
    finally:
        _current.reset(token)


def active() -> bool:
    return _current.get() is not None


def step(name: str) -> None:
    """The unit moves on to step name: the next model call, or post-processing / saving."""
    trace = _current.get()
    if trace is not None:
        trace["step"] = name


def returned() -> None:
    """A model call of the unit returned."""
    trace = _current.get()
    if trace is not None:
        trace["returned"] = int(trace.get("returned") or 0) + 1


def calls_returned() -> int:
    trace = _current.get()
    return int((trace or {}).get("returned") or 0)


def holds(**output: int) -> None:
    """What the unit's merged output holds now (entities and relations, or facts); replaces the previous value."""
    trace = _current.get()
    if trace is not None:
        trace["output"] = {k: int(v) for k, v in output.items()}


def pending(**output: int) -> None:
    """A reply that returned but is not merged into the output yet (it waits for a retry or for its other half);
    pending() without arguments clears it."""
    trace = _current.get()
    if trace is not None:
        if output:
            trace["pending"] = {k: int(v) for k, v in output.items()}
        else:
            trace.pop("pending", None)


def bank(**output: int) -> None:
    """Add a finished part of a unit split before it was sent (its facts are final but not yet saved)."""
    trace = _current.get()
    if trace is not None:
        banked = dict(trace.get("banked") or {})        # a new dict: a summary may be reading the old one
        for k, v in output.items():
            banked[k] = int(banked.get(k, 0)) + int(v)
        trace["banked"] = banked


def piece(**output: int) -> None:
    """A half of a unit split after its replies stayed cut off returned. Its facts are kept apart from the cut-off
    reply's candidates: the half asks again for facts that reply may already have held, so the two are not added."""
    trace = _current.get()
    if trace is not None:
        done = dict(trace.get("pieces") or {})            # a new dict: a summary may be reading the old one
        for k, v in output.items():
            done[k] = int(done.get(k, 0)) + int(v)
        trace["pieces"] = done


def pieces_merged() -> None:
    """Every half returned and their facts replace the cut-off reply's (pending now holds them)."""
    trace = _current.get()
    if trace is not None:
        trace.pop("pieces", None)


def result(**output: int) -> None:
    """The unit's final result, about to be saved: it is all the unit holds."""
    trace = _current.get()
    if trace is not None:
        trace["output"] = {k: int(v) for k, v in output.items()}
        trace.pop("pending", None)
        trace.pop("banked", None)
        trace.pop("pieces", None)


def classify(trace: dict[str, Any] | None) -> str:
    trace = trace or {}
    if str(trace.get("step") or "") in NO_CALL_STEPS:
        return OTHER
    return FOLLOWUP_CALL if int(trace.get("returned") or 0) else FIRST_CALL


def produced(trace: dict[str, Any] | None) -> dict[str, int]:
    """The output a failed unit had produced and lost: merged output + finished parts + a reply not yet merged; the
    halves of a split that had returned are listed apart (<kind>_in_finished_halves), not added to the cut-off
    reply's count, since both may hold the same facts."""
    out: dict[str, int] = {}
    for part in ("output", "banked", "pending"):
        for k, v in dict((trace or {}).get(part) or {}).items():
            out[k] = out.get(k, 0) + int(v)
    for k, v in dict((trace or {}).get("pieces") or {}).items():
        out[f"{k}_in_finished_halves"] = int(v)
    return out


def summarize(failed: Iterable[tuple[Any, BaseException]], traces: dict[str, dict[str, Any]], *,
              rejected: type[BaseException] | tuple[type[BaseException], ...] = ()) -> dict[str, Any]:
    """The phase record of its failed units. first_call + followup_call + other = failed_units (units the provider
    rejected included; rejected_units keeps counting those on its own). steps: where each class stopped. output_lost:
    what the followup_call and other units had produced before they failed. units: a sample with the step, the error
    type (not its message: messages may quote the document) and the output lost."""
    counts = {c: 0 for c in CLASSES}
    steps: dict[str, dict[str, int]] = {c: {} for c in CLASSES}
    lost: dict[str, int] = {}
    sample: list[dict[str, Any]] = []
    for unit, err in failed:
        uid = str(getattr(unit, "unit_id", unit))
        trace = traces.get(uid) or {}
        cls = classify(trace)
        where = str(trace.get("step") or "") or "unknown"
        counts[cls] += 1
        steps[cls][where] = steps[cls].get(where, 0) + 1
        had = produced(trace) if cls != FIRST_CALL else {}
        for k, v in had.items():
            lost[k] = lost.get(k, 0) + v
        if len(sample) < SAMPLE:
            row: dict[str, Any] = {"unit_id": uid, "class": cls, "step": where, "error": type(err).__name__}
            if rejected and isinstance(err, rejected):
                row["rejected"] = True
            if had:
                row["output"] = had
            sample.append(row)
    return {**counts, "steps": {c: s for c, s in steps.items() if s}, "output_lost": lost, "units": sample}


def cut_short(units: Iterable[Any], traces: dict[str, dict[str, Any]], *,
              breaker: type[BaseException] | tuple[type[BaseException], ...],
              rejected: type[BaseException] | tuple[type[BaseException], ...] = ()) -> dict[str, Any]:
    """The record of a phase its model calls cut short at once (the circuit breaker opened): the units that had
    failed by then, classified like any failure, and the ones cut off -- refused or stopped by the open breaker (the
    unit whose failed call opened it is among them), still running, or never started. breaker: the exception types
    of being refused or stopped (the open breaker, and the stop it sets for the units still waiting)."""
    units = list(units)
    snapshot = {str(getattr(u, "unit_id", u)): dict(traces.get(str(getattr(u, "unit_id", u))) or {}) for u in units}
    errors = [(u, snapshot[str(getattr(u, "unit_id", u))].get("error")) for u in units]
    failed = [(u, e) for u, e in errors if e is not None and not isinstance(e, breaker)]
    refused = sum(1 for _, e in errors if isinstance(e, breaker))
    running = sum(1 for t in snapshot.values() if t and "error" not in t and not t.get("done"))
    started = sum(1 for t in snapshot.values() if t)
    return {"failed_units": len(failed), "failures": summarize(failed, snapshot, rejected=rejected),
            "cut_off": {"breaker": refused, "running": running, "not_started": len(units) - started}}
