"""A background run's own events.

A background run outlives the turn that started it, so it cannot report to
that turn's ``LiveEvents``: nobody merges them any more. It reports to a
``RunEvents`` of its own, which is its reporter (``live_events.reporting``),
so whatever reports through the context's reporter (a sub-agent's summary
notice, a node inside a model call) reaches it, from any thread.

What it receives is kept, the last ``RUN_EVENTS_KEPT`` events, and a viewer
follows the run: the history first, then each event as it comes, until the
run ends. It is a ``LiveEvents`` so that what reads ``live_events.current()``
(the once-per-run notices, the summarizers' failure records) works in a
background run as in a turn.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

from agentic_cli.logging import Loggers
from agentic_cli.workflow.events import WorkflowEvent
from agentic_cli.workflow.live_events import LiveEvents
from agentic_cli.workflow.sessions import get_active_run

logger = Loggers.workflow()

#: How many of a background run's last events are kept.
RUN_EVENTS_KEPT = 1000

#: What a follower's queue carries after the last event: the run has ended.
_END = object()


class RunEvents(LiveEvents):
    """A background run's events as they come: a bounded history and live followers.

    Made inside the event loop it reports on, which it captures: ``report``
    and ``close`` may be called from any thread and never block.
    """

    def __init__(self, *, kept: int = RUN_EVENTS_KEPT) -> None:
        super().__init__()
        self._history: deque[WorkflowEvent] = deque(maxlen=kept)
        self._followers: set[asyncio.Queue[object]] = set()
        self._ended = False

    @property
    def ended(self) -> bool:
        """Whether the run has ended (``close`` was called)."""
        return self._ended

    def emit(self, event: WorkflowEvent) -> None:
        """What ``live_events.report`` calls: ``report``, naming the run in progress.

        An event that names no run is the run's in progress
        (``get_active_run``), as on a turn's ``LiveEvents``.
        """
        if event.run is None:
            event.run = get_active_run()
        self.report(event)

    def report(self, event: WorkflowEvent) -> None:
        """Keep ``event`` and hand it to every follower, from any thread."""
        self._on_loop(self._keep, event)

    def close(self) -> None:
        """The run ended: each follower ends after the events before it."""
        self._on_loop(self._end)

    def history(self) -> list[WorkflowEvent]:
        """The kept events, oldest first (a copy)."""
        return list(self._history)

    async def follow(self) -> AsyncIterator[WorkflowEvent]:
        """The history, then each event as it comes, until the run ends."""
        queue: asyncio.Queue[object] = asyncio.Queue()
        for event in self._history:
            queue.put_nowait(event)
        if self._ended:
            queue.put_nowait(_END)
        else:
            self._followers.add(queue)
        try:
            while True:
                item = await queue.get()
                if item is _END:
                    return
                assert isinstance(item, WorkflowEvent)
                yield item
        finally:
            self._followers.discard(queue)

    def _keep(self, event: WorkflowEvent) -> None:
        self._history.append(event)
        for queue in self._followers:
            queue.put_nowait(event)

    def _end(self) -> None:
        self._ended = True
        for queue in self._followers:
            queue.put_nowait(_END)
        self._followers.clear()

    def _on_loop(self, call: Callable[..., None], *args: Any) -> None:
        """Run ``call`` on the loop this was made in: at once there, else handed to it."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            call(*args)
            return
        try:
            self._loop.call_soon_threadsafe(call, *args)
        except RuntimeError:  # the loop is closed: nobody is listening
            logger.debug("run_event_dropped")
