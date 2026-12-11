"""A background sub-agent's questions and permission prompts, put to the user (``BackgroundInput``).

A background run works after the turn that started it, so that turn's
dialogs cannot take its requests. The app is each manager's background
approver instead (``set_background_input``, given to every manager the
workflow controller publishes). A request first waits (``ready``), its run
``input_required`` with its working slot lent and the status bar saying
``agents: 1 needs you``, until the user can be asked:

- at once in the view of the run's instance (or of a run it works under),
  where the prompt shows as in a turn;
- else once the run's conversation is the open one and it is idle
  (``BackgroundNotices.idle``: no turn, no line or command being handled,
  no view, an empty input line): at once, else when the turn lock is let go
  (a turn, a notice, ``/compact`` or a switch has ended:
  ``TurnLock.on_release``), after each line or command the app took, and at
  the job monitor's tick (a line cleared without being sent). Another
  conversation's waits until it is opened, and the app says where to
  answer it (``NEEDS_YOU_ELSEWHERE``: "researcher-2 of conversation <id>
  needs you: /resume <id> to answer it."), once each time a run waits so;
- only while the prompt runs (``running``): before, it waits for it; after
  (the app exits), until the exit's release interrupts the run.

Then ``ask`` shows the dialog through the message processor's dialog path,
one at a time with the turns' (``MessageProcessor.ask``), titled for the
instance (``researcher-2 · Permission``, ``researcher-2 asks``). Esc gives
the dialog's default: a permission prompt denies that one call, a question
gets an empty answer, and the run goes on. A dialog the session's end
withdraws (the app exits with it on screen) leaves its run waiting, as a
request does after the prompt, until the release interrupts it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agentic_cli.logging import Loggers
from agentic_cli.workflow.sessions import get_active_turn

if TYPE_CHECKING:
    from agentic_cli.workflow.events import UserInputRequest
    from agentic_cli.workflow.sessions import RunRef, SessionRef

logger = Loggers.cli()

#: What the app says of a background run of a conversation it left (not the
#: open one) whose request waits: where to answer it. Once until one of the
#: run's requests is asked.
NEEDS_YOU_ELSEWHERE = (
    "{instance} of conversation {conversation} needs you: "
    "/resume {conversation} to answer it."
)


@dataclass(eq=False)
class _Waiting:
    """A request waiting until the user can be asked: its conversation, and
    the future set then."""

    request: "UserInputRequest"
    conversation: "SessionRef | None"
    moment: "asyncio.Future[None]"


class BackgroundInput:
    """The app's approver of its background sub-agents' requests.

    Args:
        app: The app (``BaseCLIApp``): its conversation, its view, its
            session, its message processor, its notices' idle rule and its
            workflow controller.
    """

    def __init__(self, app: Any) -> None:
        self._app = app
        # Asked only while the prompt runs (``running``).
        self._running = False
        self._waiting: list[_Waiting] = []
        # Dialogs of background requests on screen now.
        self._shown = 0
        # The runs of left conversations whose waiting request was said, by
        # (conversation, run id): said once until one of the run's requests
        # is asked.
        self._said: set[tuple["SessionRef | None", str]] = set()

    @property
    def waiting(self) -> int:
        """How many requests wait until the user can be asked."""
        return len(self._waiting)

    @property
    def showing(self) -> bool:
        """Whether a background request's dialog is on screen: the main
        agent is not told anything meanwhile (``BackgroundNotices.idle``)."""
        return self._shown > 0

    async def ready(self, request: "UserInputRequest") -> None:
        """Return once the user can be asked ``request`` (the manager's
        ``ready``): at once when it can be now, else when ``wake`` finds it
        can. Called in the run's own context, whose active turn is its
        conversation."""
        conversation = get_active_turn()
        if self._may_ask(request, conversation):
            return
        waiting = _Waiting(request, conversation, asyncio.get_running_loop().create_future())
        self._waiting.append(waiting)
        logger.info("background_request_waits", request_id=request.request_id)
        self._show_agents()
        self._say_where(waiting)
        try:
            await waiting.moment
        finally:
            if waiting in self._waiting:
                self._waiting.remove(waiting)

    async def ask(self, request: "UserInputRequest") -> str:
        """Ask the user ``request`` now (the manager's ``ask``): in the view
        of its instance as a turn there asks, else in a dialog of its own;
        the answer.

        After the prompt ended, or when the session's end withdrew the
        dialog, it waits until its run is interrupted (the exit's release
        cancels it): no dialog shows, and the run is not answered.
        """
        app = self._app
        if self._running:
            conversation = get_active_turn()
            if request.run is not None:
                # Asked: a request the run makes after it is said again.
                self._said.discard((conversation, request.run.run or ""))
            processor = self._processor_for(request, conversation)
            self._shown += 1
            try:
                return await processor.ask(request, app.session, app.settings)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is None or task.cancelling():
                    raise  # the run is stopped: the dialog goes with it
                logger.info("background_request_withdrawn", request_id=request.request_id)
            finally:
                self._shown -= 1
                # What ended while the dialog showed is told now, and the
                # request that waited for it is asked.
                app._background_notices.due()
                self.wake()
        # Nobody can answer now: the run waits for the release that interrupts it.
        await asyncio.get_running_loop().create_future()
        raise AssertionError("unreachable: only a cancel ends the wait")  # pragma: no cover

    def wake(self) -> None:
        """Let each waiting request the user can be asked now go on; of the
        others, say where to answer one whose conversation was left since."""
        for waiting in list(self._waiting):
            if waiting.moment.done():
                continue
            if self._may_ask(waiting.request, waiting.conversation):
                waiting.moment.set_result(None)
            else:
                self._say_where(waiting)

    def _say_where(self, waiting: _Waiting) -> None:
        """Say where to answer ``waiting`` when its conversation is not the
        open one: ``/resume`` it (``NEEDS_YOU_ELSEWHERE``), once per run
        until a request of the run is asked (``ask``), only while the prompt
        runs. Nothing else on screen says it waits: the status bar counts
        the open conversation's runs alone."""
        run, conversation = waiting.request.run, waiting.conversation
        if not self._running or run is None or conversation is None:
            return
        if conversation.session_id == self._app._session_id:
            return
        key = (conversation, run.run or "")
        if key in self._said:
            return
        self._said.add(key)
        self._app.session.add_message("system", NEEDS_YOU_ELSEWHERE.format(
            instance=run.instance, conversation=conversation.session_id,
        ))

    def stop_asking(self) -> None:
        """Ask no more: the prompt has ended. ``running`` ends later, after
        what the exit still waits for, and no dialog may open meanwhile."""
        self._running = False

    @asynccontextmanager
    async def running(self) -> AsyncIterator["BackgroundInput"]:
        """Ask while the block runs (the prompt's life): the requests waiting
        for it are woken as it starts, and none is asked once it ends."""
        self._running = True
        self.wake()
        try:
            yield self
        finally:
            self._running = False

    def _may_ask(self, request: "UserInputRequest", conversation: "SessionRef | None") -> bool:
        """Whether the user can be asked ``request``, of ``conversation``'s run, now."""
        if not self._running:
            return False
        app = self._app
        view = app.agent_view
        if view is not None:
            return self._in_view(view, request, conversation)
        if not app._background_notices.idle():
            return False
        return conversation == _open_conversation(app)

    def _processor_for(
        self, request: "UserInputRequest", conversation: "SessionRef | None"
    ) -> Any:
        """The message processor that asks ``request``: the view's, in the view
        of its instance; else the app's."""
        view = self._app.agent_view
        if view is not None and self._in_view(view, request, conversation):
            return view.processor
        return self._app._message_processor

    def _in_view(self, view: Any, request: "UserInputRequest", conversation: Any) -> bool:
        """Whether ``request`` comes from ``view``'s instance, or a run under one of its."""
        if view.conversation != conversation:
            return False
        try:
            records = self._app.workflow.agent_runs.records(conversation)
        except (RuntimeError, AttributeError):
            return False
        return _under(request.run, view.instance, {r.ref.run: r.ref for r in records})

    def _show_agents(self) -> None:
        """Draw the status bar's agents segment now: a run waits on the user."""
        monitor = getattr(self._app, "_job_monitor", None)
        if monitor is not None:
            monitor.show_agents()


def _open_conversation(app: Any) -> "SessionRef | None":
    """The conversation the app has open, as its workflow names it (its user
    the settings' default user, as the CLI's turns are); None when no
    workflow is ready."""
    controller = app._workflow_controller
    if not controller.is_ready:
        return None
    return controller.workflow.session_ref(app._session_id)


def _under(run: "RunRef | None", instance: str, refs: dict[str | None, "RunRef"]) -> bool:
    """Whether ``run`` is ``instance``'s, or works under one of its runs (``refs``: by run id)."""
    seen: set[str | None] = set()
    while run is not None and run.run not in seen:
        if run.instance == instance:
            return True
        seen.add(run.run)
        run = refs.get(run.parent_run)
    return False
