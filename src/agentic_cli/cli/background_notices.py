"""When the CLI tells the main agent its background sub-agents ended (``BackgroundNotices``).

A background run that ended waits untold (the manager's
``untold_background``) until the CLI finds its conversation open and idle:
no turn runs (the turn lock is free), no line or command is being handled
(``/settings``' dialog, the ``/resume`` picker), no sub-agent's view is open,
and the input line is empty. Then one notice turn tells the main agent every
run of the conversation that ended since the last
(``ConversationCore.deliver_background``, drawn as a job's notice is), and
the runs that ended while it ran are the next notice, told right after it.
``job_auto_resume`` does not gate it: that setting is the jobs'.

It is tried, in the task of whoever asks, after a user turn, when a
conversation is opened (``/resume``) and on ``/back`` (``tell``); and, in a
task of its own, while the app waits at the prompt, as a background run ends
(the manager's ``on_background_end``, which the controller installs on every
manager it publishes), when a line or command has been handled, when the
startup resume is done, and at the job monitor's tick, which finds the runs
that ended while the app was not idle (``due``). A notice whose turn could
not start is not tried by the tick: it is tried after the next turn the user
types (``tell``). The prompt stays open
meanwhile, as for a view's run: a line typed then waits for the turn lock,
``/agent <id>`` waits for the notice turn to end before it opens the view
(``open_view``), and Ctrl+C stops the notice turn through a binding of the
session's own (``bind_ctrl_c``), active only while it runs.
Its runs were marked told as its turn started: they are not told again.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings

from agentic_cli.logging import Loggers

if TYPE_CHECKING:
    from agentic_cli.workflow.agents import RunRecord
    from agentic_cli.workflow.sessions import RunRef, SessionRef

logger = Loggers.cli()

#: What the startup resume says of the background runs that wait to be told.
ENDED_UNTOLD_ONE = (
    "A background sub-agent ended since the main agent was last told: "
    "it is told once the app is idle."
)
ENDED_UNTOLD = (
    "{count} background sub-agents ended since the main agent was last told: "
    "they are told once the app is idle."
)


def input_line(session: Any) -> str:
    """The text on the prompt's input line: thinking-prompt's ``default_buffer``
    (a session without one, a fake, has none)."""
    text = getattr(getattr(session, "default_buffer", None), "text", "")
    return text if isinstance(text, str) else ""


def untold_of(controller: Any, session_id: str | None, user_id: str | None) -> list["RunRecord"]:
    """The background runs of the conversation (``session_id``, ``user_id``)
    that ended untold, in end order: the one rule every caller reads them by
    (the schedule, the delivery, the startup line, the status bar's ``↻N``).
    None when no workflow is ready or it keeps none."""
    if not controller.is_ready:
        return []
    of_workflow = getattr(controller.workflow, "untold_background", None)
    if of_workflow is None:
        return []
    return list(of_workflow(session_id, user_id))


def untold(app: Any) -> list["RunRecord"]:
    """The background runs of the app's open conversation that ended untold."""
    return untold_of(app._workflow_controller, app._session_id, app.settings.default_user)


class BackgroundNotices:
    """When the app tells its main agent its background sub-agents ended.

    Args:
        app: The app (``BaseCLIApp``): its conversation, its turn lock, its
            view, its session and its workflow controller.
    """

    def __init__(self, app: Any) -> None:
        self._app = app
        # Tried in a task of its own only while the prompt runs (``running``).
        self._running = False
        self._context: contextvars.Context | None = None
        self._task: asyncio.Task[None] | None = None
        # A due that came while the task was trying: it tries once more.
        self._again = False

    @property
    def telling(self) -> bool:
        """Whether a notice is being tried in a task of its own (Ctrl+C stops it)."""
        return self._task is not None and not self._task.done()

    def idle(self) -> bool:
        """Whether the open conversation is idle: the workflow ready, no turn
        (the turn lock free), no line or command being handled but the
        caller's own (``BaseCLIApp._handling_input``: a command holds no
        turn lock; the handler tells at its own end), no sub-agent's view, no
        dialog of a background sub-agent's request on screen and an empty
        input line."""
        app = self._app
        return (
            app._workflow_controller.is_ready
            and not app._turn_lock.locked()
            and not (app._handling_input - {asyncio.current_task()})
            and not app._background_input.showing
            and app.agent_view is None
            and not input_line(app.session)
        )

    async def tell(self) -> int:
        """Tell the main agent now, in the caller's task, while the conversation is idle.

        One notice turn for the runs that ended untold, then one more for
        those that ended while it ran, until none waits or the conversation
        is no longer idle.

        Returns:
            How many notice turns ran.

        Raises:
            asyncio.CancelledError: Ctrl+C stopped a notice turn
                (``CANCELLED_LINE`` has been said, once).
        """
        app = self._app
        turns = 0
        while self.idle() and await app._conversation.deliver_background(app._turn_parts()):
            turns += 1
        return turns

    def ended(self, conversation: "SessionRef | None", ref: "RunRef") -> None:
        """A background run ended (the manager's ``on_background_end``): the
        status bar's agents segment is drawn again, and the notice is due.

        Called in the run's owner task: nothing runs here but scheduling.
        """
        monitor = getattr(self._app, "_job_monitor", None)
        if monitor is not None:
            monitor.show_agents()
        self.due()

    def due(self) -> None:
        """Try to tell the main agent soon, in a task of its own, while the app
        waits at the prompt; not otherwise (the turn's end, ``/back`` or the
        next tick tries again). A due while one tries makes it try once more.

        The task runs in the app's context, as the prompt's input handler
        does, never in the caller's (a run's owner task has a background
        run's own).
        """
        if not self._running:
            return
        if self.telling:
            self._again = True
            return
        if not self.idle():
            return
        waiting = untold(self._app)
        if not waiting or self._app._conversation.background_stuck(
            frozenset(record.ref.run or "" for record in waiting)
        ):
            return
        assert self._context is not None
        self._task = asyncio.get_running_loop().create_task(
            self._try(), name="background notice", context=self._context.copy()
        )

    async def _try(self) -> None:
        """``tell``, once more for each due that came meanwhile. A failure is
        the log's: the turn said its own.

        ``tell`` itself goes on while runs ended during a notice; the extra
        round covers a ``tell`` that ended on an unexpected exception."""
        while True:
            self._again = False
            try:
                await self.tell()
            except asyncio.CancelledError:
                return  # Ctrl+C, or the prompt ended: said by the turn
            except Exception:  # noqa: BLE001 - a notice never ends the app
                logger.warning("background_notice_failed", exc_info=True)
            if not self._again:
                return

    async def settled(self) -> None:
        """Wait until no notice is being tried in a task of its own."""
        while self._task is not None and not self._task.done():
            await asyncio.wait({self._task})

    def stop(self) -> bool:
        """Stop the notice being tried in a task of its own (Ctrl+C). Whether one was."""
        if not self.telling:
            return False
        assert self._task is not None
        self._task.cancel()
        return True

    @asynccontextmanager
    async def running(self) -> AsyncIterator["BackgroundNotices"]:
        """Tell in a task of its own while the block runs (the prompt's life):
        the app's context is the one its tasks run in, and the one trying as
        the block ends is stopped and waited for."""
        self._context = contextvars.copy_context()
        self._running = True
        try:
            yield self
        finally:
            self._running = False
            task, self._task = self._task, None
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait({task})

    def bind_ctrl_c(self, session: Any) -> bool:
        """Make Ctrl+C stop a notice turn that runs in a task of its own.

        thinking-prompt's Ctrl+C cancels the input handler's task, which this
        is not: the session's key bindings get one more, active only while
        it runs, as a view's run has (``agent_view.bind_ctrl_c``).

        Returns:
            Whether it was bound: a session whose application has no key
            bindings of prompt_toolkit's own (a fake) gets none.
        """
        bindings = getattr(getattr(session, "app", None), "key_bindings", None)
        if not isinstance(bindings, KeyBindings):
            return False

        @bindings.add("c-c", filter=Condition(lambda: self.telling))
        def stop_the_notice(event: Any) -> None:
            self.stop()

        return True
