"""The status bar's agents segment: the open conversation's background sub-agents at work.

``agents: 2 working · 1 queued · 1 needs you``: the runs of its background
trees (each background run and every run under it) that work (``running``),
wait for a background slot (``queued``) or wait on the user
(``input_required``), each part only when it counts any; none when no run of
a background tree works. A blocking run of a turn is the turn's, shown by its
events box, and counts here only under a background run.
``WorkflowController.agents_status_segment`` holds it, published by the job
monitor (``JobMonitor.show_agents``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from agentic_cli.workflow.agents import BACKGROUND, RUN_INPUT_REQUIRED, RUN_QUEUED, RUN_RUNNING

if TYPE_CHECKING:
    from agentic_cli.workflow.agents import RunRecord

#: How the segment opens.
AGENTS_SEGMENT = "agents: "


def agents_segment(records: Sequence["RunRecord"]) -> str | None:
    """The agents segment of a conversation whose runs are ``records`` (in start order); None when no background run works.

    A run is in a background tree when it is a background run, or its parent
    run is in one (a parent is met before its children: ``records`` are in
    start order).
    """
    tree: set[str] = set()
    working = queued = asking = 0
    for record in records:
        if record.mode != BACKGROUND and record.ref.parent_run not in tree:
            continue
        tree.add(record.ref.run or "")
        if record.status == RUN_RUNNING:
            working += 1
        elif record.status == RUN_QUEUED:
            queued += 1
        elif record.status == RUN_INPUT_REQUIRED:
            asking += 1
    parts = [
        f"{count} {label}"
        for count, label in ((working, "working"), (queued, "queued"), (asking, "needs you"))
        if count
    ]
    return AGENTS_SEGMENT + " · ".join(parts) if parts else None
