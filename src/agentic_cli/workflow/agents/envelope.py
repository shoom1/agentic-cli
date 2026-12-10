"""A delegation's result envelope: how a sub-agent run's end reaches its parent.

A blocking delegation's tool result is its run's envelope::

    {"success": true, "agent": "researcher-2", "run": "researcher-2#1",
     "status": "completed", "partial": false, "result": "<final text>", "error": null}

``success`` is true only for a completed run, partial or not; any other end
(``failed``, ``refused``, ``cancelled``, ``interrupted``) has a one-line
``error`` and whatever text the run produced in ``result``, and a cancelled
run's also says who cancelled it (``cancelled_by``: ``parent``, ``user`` or
``limit``). A run that did not complete fully (partial, failed, cancelled,
interrupted) also names the tasks it left open, so its parent can continue it.
``read_envelope`` finds an envelope in a delegation's result as
either backend's ``TOOL_RESULT`` carries it. Once the user has worked with an
instance directly, the root is told its latest envelope in a notice
(``view_notice``), and the background runs that ended since its last notice
in one (``background_notice``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from agentic_cli.workflow.agents.runs import (
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_END_STATUSES,
    RUN_REFUSED,
    RunRecord,
)
from agentic_cli.workflow.sessions import RunRef

#: A run that reached its most model calls: completed, its answer partial.
STEP_LIMIT_ERROR = "step limit reached"
#: A run cancelled at its time limit.
TIME_LIMIT_ERROR = "time limit reached"
#: A run cancelled at its token limit.
TOKEN_LIMIT_ERROR = "token limit reached"
#: A run its turn stopped (Ctrl+C), or a process or a manager that ended under it.
INTERRUPTED_ERROR = "interrupted before it finished"
#: Who may cancel a run: its parent, the user, or one of its limits.
CANCELLED_BY = frozenset({"parent", "user", "limit"})

#: What the root is told once the user has worked with one of its sub-agents directly.
VIEW_NOTICE = "The user worked with {instance} directly; its latest result: {envelope}"

#: The header of a notice the root gets that no user wrote.
BACKGROUND_NOTICE_HEADER = "[Automatic sub-agent notification — not written by the user]"
#: What the root is asked once one background run ended.
BACKGROUND_NOTICE_ASK = (
    "A sub-agent you started in the background has finished. Tell the user what it means."
)
#: What the root is asked once several background runs ended.
BACKGROUND_NOTICE_ASK_SEVERAL = (
    "Sub-agents you started in the background have finished. "
    "Tell the user what their results mean."
)
#: The sentence naming the background runs the app closed under (``{runs}``: ``<id> (<title>)``, comma-separated).
INTERRUPTED_AT_CLOSE = (
    "These sub-agents were interrupted when the app closed: {runs}. "
    "Continue one with message_agent, or ask the user."
)

#: The keys every envelope has, in the order it lists them.
_KEYS = ("success", "agent", "run", "status", "partial", "result", "error")


def envelope(
    ref: RunRef,
    status: str,
    *,
    result: str = "",
    partial: bool = False,
    error: str | None = None,
    cancelled_by: str | None = None,
    open_tasks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The envelope of the run ``ref``, ended with ``status``.

    ``error`` is made one line (its whitespace runs, line breaks among them,
    each one space). ``open_tasks``, when it holds any, ends the envelope as
    its ``open_tasks`` key. ``cancelled_by`` is given exactly when ``status`` is
    ``cancelled``.

    Raises:
        ValueError: ``ref`` is the root's own work (no run), ``status`` is
            no run's end, or ``cancelled_by`` is missing, misplaced or not
            one of ``CANCELLED_BY``.
    """
    if ref.run is None:
        raise ValueError("An envelope is a sub-agent run's; the root's own work has none.")
    if status not in RUN_END_STATUSES:
        raise ValueError(
            f"An envelope is made at a run's end: {status!r} is not one of "
            f"{', '.join(sorted(RUN_END_STATUSES))}."
        )
    if (status == RUN_CANCELLED) != (cancelled_by is not None):
        raise ValueError(
            "cancelled_by names who cancelled a cancelled run, and only a cancelled run: "
            f"status {status!r}, cancelled_by {cancelled_by!r}."
        )
    if cancelled_by is not None and cancelled_by not in CANCELLED_BY:
        raise ValueError(
            f"cancelled_by must be one of {', '.join(sorted(CANCELLED_BY))}, not {cancelled_by!r}."
        )
    value: dict[str, Any] = {
        "success": status == RUN_COMPLETED,
        "agent": ref.instance,
        "run": ref.run,
        "status": status,
        "partial": partial,
        "result": result,
        "error": None if error is None else " ".join(error.split()),
    }
    if cancelled_by is not None:
        value["cancelled_by"] = cancelled_by
    if open_tasks:
        value["open_tasks"] = list(open_tasks)
    return value


def open_task_descriptions(tasks: Sequence[Mapping[str, Any]]) -> list[str]:
    """The descriptions of the tasks whose status is not ``completed``, in their order.

    A task without a status is pending; one the agent marked ``cancelled``
    counts as open; one without a text description is left out.
    """
    return [
        task["description"]
        for task in tasks
        if isinstance(task.get("description"), str) and task.get("status", "pending") != "completed"
    ]


def record_envelope(record: RunRecord) -> dict[str, Any]:
    """The envelope of an ended run from its record alone.

    The record keeps the head of the result (``RESULT_MAX``), so this is what
    a notice carries for a run that ended in an earlier process.

    Raises:
        ValueError: The record's run has not ended (``envelope``'s refusals).
    """
    full = record.status == RUN_REFUSED or (record.status == RUN_COMPLETED and not record.partial)
    return envelope(
        record.ref,
        record.status,
        result=record.result,
        partial=record.partial,
        error=record.error,
        cancelled_by=record.cancelled_by if record.status == RUN_CANCELLED else None,
        open_tasks=None if full else open_task_descriptions(record.tasks),
    )


def background_notice(
    ended: Sequence[RunRecord],
    interrupted: Sequence[RunRecord],
    *,
    envelopes: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """The notice telling the root which background runs ended; None when none did.

    The header, then, for ``ended`` (in the order given), the ask and each
    run's envelope as JSON, a line each: the one in ``envelopes`` under its
    run id (the envelope as the manager's cap left it), else its record's
    (``record_envelope``). ``interrupted`` are runs the app closed under,
    named in one last sentence.
    """
    lines = [BACKGROUND_NOTICE_HEADER]
    if ended:
        lines.append(BACKGROUND_NOTICE_ASK_SEVERAL if len(ended) > 1 else BACKGROUND_NOTICE_ASK)
        kept = envelopes or {}
        for record in ended:
            found = kept.get(record.ref.run or "")
            lines.append(
                json.dumps(dict(found) if found is not None else record_envelope(record),
                           ensure_ascii=False)
            )
    if interrupted:
        runs = ", ".join(f"{r.ref.instance} ({r.title})" for r in interrupted)
        lines.append(INTERRUPTED_AT_CLOSE.format(runs=runs))
    return "\n".join(lines) if (ended or interrupted) else None


def view_notice(instance: str, latest: Mapping[str, Any]) -> str:
    """The notice that tells the root the user worked with ``instance``: its latest envelope as JSON."""
    return VIEW_NOTICE.format(
        instance=instance, envelope=json.dumps(dict(latest), ensure_ascii=False)
    )


def read_envelope(value: Any) -> dict[str, Any] | None:
    """The envelope in a delegation's result, as either backend's ``TOOL_RESULT`` carries it.

    ``value`` is a dict (ADK's function response), or the JSON text of one
    (a Deep Agents ``ToolMessage``'s content). A copy of it when it has the
    envelope's keys; None for anything else: the error result of a call
    that started no run, any other result, text that does not parse. Never
    raises.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, Mapping) or not all(key in value for key in _KEYS):
        return None
    return dict(value)
