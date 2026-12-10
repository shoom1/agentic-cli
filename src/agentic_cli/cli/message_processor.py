"""Message processing for agentic CLI applications.

This module provides:
- MessageProcessor: Handles user message processing through workflow
"""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

from thinking_prompt import ButtonConfig, Dialog, TextField

from agentic_cli.cli.dialogs import dialog_lock
from agentic_cli.constants import truncate
from agentic_cli.logging import Loggers, bind_context
from agentic_cli.workflow.agents.runs import (
    RUN_INPUT_REQUIRED,
    RUN_QUEUED,
    RUN_RUNNING,
    RUN_STARTED,
)
from agentic_cli.workflow.sessions import ConversationChangedError, instance_of

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from agentic_cli.cli.usage_tracker import UsageTracker
    from agentic_cli.config import BaseSettings
    from agentic_cli.cli.workflow_controller import WorkflowController
    from agentic_cli.workflow import WorkflowEvent
    from agentic_cli.workflow.context import CompactResult
    from agentic_cli.workflow.events import UserInputRequest
    from agentic_cli.workflow.sessions import SessionRef
    from thinking_prompt import Placement, ThinkingBox, ThinkingPromptSession


logger = Loggers.cli()

# The line that says the request was stopped. Ctrl+C stops the request the
# agent is processing (thinking-prompt 0.4 cancels the input handler running
# it), and this is 0.4's own line for that. The boxes the request's
# processing opened end with it, out of the transcript, so 0.4 has none left
# to end and says nothing; the request says this line in its place, once.
CANCELLED_LINE = "Operation cancelled..."
#: The line before a notice turn that tells the main agent its background
#: sub-agents ended (``runs``: ``<instance> (<status>)``, comma-separated).
BACKGROUND_TELLING_ONE = "↻ Background sub-agent ended: {runs} — telling the main agent."
BACKGROUND_TELLING = "↻ Background sub-agents ended: {runs} — telling the main agent."

# Under a free-text question's answer field. thinking-prompt opens a text
# field for viewing: keys typed at it before Enter are dropped.
ANSWER_HINT = "Press Enter to type your answer, Enter again to keep it"

# How much of a sub-agent's text its status line shows.
_SUBAGENT_LINE = 80

# The memory tools that change what memory holds: each success is shown.
_MEMORY_WRITES = frozenset({"save_memory", "update_memory", "delete_memory"})

# What /compact says when there is nothing to summarize, and on a backend
# without it.
NOTHING_TO_SUMMARIZE = "Nothing to summarize yet."
COMPACT_NOT_SUPPORTED = "/compact is not supported on this backend"


def _rate_limited(error: str) -> str:
    """What the CLI says of a turn a provider rate-limited: ``error``, and why
    it was not run again."""
    return (
        f"Rate limited: {error}\n"
        "The turn was not retried: the backend accepts and persists the input "
        "before the first event, so running it again would duplicate this turn "
        "(and repeat any tool calls it made). Send the request again once the "
        "limit resets."
    )


def _conversation_changed(error: str) -> str:
    """What the CLI says of a turn whose conversation another process changed."""
    return f"{error} Send your message again to go on from what it holds now."


@asynccontextmanager
async def _says_so_when_stopped(
    ui: "ThinkingPromptSession", jobs: "Callable[[], Any] | None" = None
) -> "AsyncIterator[None]":
    """Say ``CANCELLED_LINE`` once when the request inside is stopped.

    A request can be stopped at any stage: while it waits for the workflow to
    start, while a job's resume looks its conversation up, or during its turn.
    Whatever that stage opened ends with it, out of the transcript, and this
    says once, wherever the cancel landed, that the request was stopped.

    Ctrl+C stops the request, not the jobs it put in the background: they
    run on, and each one it submitted that is still queued or running is
    named, with how to stop it (``jobs`` returns the job manager, or None).
    The job manager is asked on a worker thread, after the line is said: a
    second Ctrl+C while it answers leaves the jobs unnamed.
    """
    started = time.time()
    try:
        yield
    except asyncio.CancelledError:
        ui.add_message("system", CANCELLED_LINE)
        logger.info("message_cancelled_by_user")
        manager = jobs() if jobs is not None else None
        running = (
            [] if manager is None
            else await asyncio.to_thread(_jobs_started_since, manager, started)
        )
        if running:
            names = ", ".join(f"{r.name} ({r.job_id})" for r in running)
            ui.add_message(
                "system",
                f"Still running in the background: {names}. Stop one with /jobs cancel <id>.",
            )
        raise


def _job_manager(controller: "WorkflowController") -> Any | None:
    """The running workflow's job manager, or None (no workflow yet, or no jobs)."""
    try:
        workflow = controller.workflow
    except RuntimeError:
        return None
    return getattr(workflow, "job_manager", None)


def _jobs_started_since(manager: Any, started: float) -> list[Any]:
    """The jobs submitted since ``started`` that are still queued or running, oldest first.

    It takes the jobs directory's lock: called on a worker thread.
    """
    try:
        records = manager.list(active_only=True)
    except Exception:  # noqa: BLE001 - the cancel line is said; the jobs are a courtesy
        logger.debug("cancel_job_listing_failed", exc_info=True)
        return []
    return sorted(
        (r for r in records if r.submitted_at >= started), key=lambda r: r.submitted_at
    )


def _richify_task_display(plain: str) -> str:
    """Convert plain task checklist to rich ANSI-colored display.

    Task box uses full-color styling (not dim grey like thinking/tool boxes):
    - Completed: green ✓, dim text (done = de-emphasised)
    - In-progress: yellow ▸, bold text (active = prominent)
    - Pending: ○, plain text (upcoming = visible)
    - Cancelled: red ✗, dim text (irrelevant = de-emphasised)
    - Section headers: bold

    Text keeps the terminal's own foreground, never a fixed white: the box
    shows these colors as they are, under every theme, and white is a light
    grey on a light terminal.
    """
    from thinking_prompt import rich_to_ansi

    def _esc(text: str) -> str:
        """Escape Rich markup brackets in task text."""
        return text.replace("[", "\\[")

    lines = []
    for line in plain.splitlines():
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith("[✓]"):
            lines.append(f"{indent}[green]✓[/green] [dim]{_esc(stripped[4:])}[/dim]")
        elif stripped.startswith("[▸]"):
            lines.append(
                f"{indent}[yellow]▸[/yellow] [bold]{_esc(stripped[4:])}[/bold]"
            )
        elif stripped.startswith("[ ]"):
            lines.append(f"{indent}○ {_esc(stripped[4:])}")
        elif stripped.startswith("[-]"):
            lines.append(
                f"{indent}[red]✗[/red] [dim]{_esc(stripped[4:])}[/dim]"
            )
        else:
            lines.append(f"[bold]{_esc(line)}[/bold]")
    return rich_to_ansi("\n".join(lines))


# === Turn results ===


class TurnStatus(str, Enum):
    """Outcome of one processed turn.

    - ``COMPLETED`` — the event stream ran to the end.
    - ``CANCELLED`` — the user pressed Ctrl+C. ``process()`` no longer returns
      it: a cancelled turn raises ``asyncio.CancelledError``.
    - ``FAILED`` — the workflow raised; ``TurnResult.error`` says why.
    - ``UNAVAILABLE`` — the turn never started (workflow not initialized, or a
      job whose originating conversation is gone).
    """

    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class TurnResult:
    """Explicit outcome of ``MessageProcessor.process``/``process_resume``.

    Callers that own durable state (the background-job coordinator) must key
    off ``delivered`` rather than "the coroutine returned without raising" —
    that is what let a failed resume be recorded as delivered and dropped.
    """

    status: TurnStatus
    error: str | None = None
    # True once the turn produced output or ran a tool, i.e. a replay of the
    # whole turn would duplicate side effects.
    partial: bool = False

    @property
    def delivered(self) -> bool:
        """True only when the turn ran to completion."""
        return self.status is TurnStatus.COMPLETED


# === Context warnings ===


def _counted(count: int, noun: str) -> str:
    """``"1 message"``, ``"48 messages"``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _trimmed_warning(metadata: dict) -> str:
    """What a CONTEXT_TRIMMED event tells the user.

    A summary: ``"Context summarized: 48 messages, 152k → 9k tokens"`` (the
    token counts when it gave them). Turns left out of one request:
    ``"Context: 3 earlier turns left out of this request to fit the
    window"``. Anything else, or a summary or trim without its counts:
    ``"Context trimmed: N messages removed (<source>)"``.
    """
    from agentic_cli.cli.usage_tracker import format_tokens

    source = metadata.get("source", "unknown")
    summarized = metadata.get("messages_summarized")
    dropped = metadata.get("turns_dropped")
    if source in ("summarization", "compact") and summarized is not None:
        warning = f"Context summarized: {_counted(summarized, 'message')}"
        before, after = metadata.get("tokens_before"), metadata.get("tokens_after")
        if before is not None and after is not None:
            warning += f", {format_tokens(before)} → {format_tokens(after)} tokens"
        return warning
    if source == "fit_guard" and dropped is not None:
        return (
            f"Context: {_counted(dropped, 'earlier turn')} left out of this request "
            "to fit the window"
        )
    removed = metadata.get("messages_removed")
    if removed is not None:
        return f"Context trimmed: {removed} messages removed ({source})"
    return f"Context window trimmed ({source})"


async def _compacting(
    workflow: object,
    session: "SessionRef",
    focus: str | None,
    outcome: dict,
) -> "AsyncIterator[WorkflowEvent]":
    """``workflow.compact(session, focus)`` as a turn's event source.

    What it reports while it runs (a summary starting, its usage, what it
    did) is yielded as it comes (``live_events.merged``): it runs inside the
    reporter, in the merge's pump task, so the reporter is set and reset
    there and nothing context-local is held across a yield. What it returns,
    or raises, goes to ``outcome`` (``"result"``, ``"error"``; ``"reported"``
    once a ``CONTEXT_TRIMMED`` passed), for ``/compact`` to say as itself
    rather than as a failed turn.
    """
    from agentic_cli.workflow import EventType, live_events

    live = live_events.LiveEvents()

    async def run() -> "AsyncIterator[WorkflowEvent]":
        with live_events.reporting(live):
            try:
                outcome["result"] = await workflow.compact(session, focus)
            except Exception as error:  # noqa: BLE001 - /compact says it
                outcome["error"] = error
        if False:  # pragma: no cover - an event source that yields nothing itself
            yield

    async with aclosing(live_events.merged(run(), live)) as events:
        async for event in events:
            if event.type is EventType.CONTEXT_TRIMMED:
                outcome["reported"] = True
            yield event


# === Event Processing State ===


@dataclass
class _EventProcessingState:
    """Mutable state shared across event handlers during process()."""

    usage_tracker: "UsageTracker | None" = field(default=None, repr=False)
    workflow_controller: "WorkflowController | None" = field(default=None, repr=False)
    status_line: str = "Processing..."
    thinking_started: bool = False
    thinking_content: list[str] = field(default_factory=list)
    response_content: list[str] = field(default_factory=list)
    # Set once the turn emits assistant text or runs a tool: the turn is then
    # observably partial, which the caller records on a failed TurnResult (and
    # a cancel logs). (It is not a retry gate — the harness never replays a
    # turn.)
    side_effects_seen: bool = False
    # First non-recoverable ERROR event seen. The stream may keep going (the
    # backend decides), but the turn's outcome is FAILED, never delivered.
    fatal_error: str | None = None
    # The sub-agent run whose event is being handled (its instance,
    # ``researcher-2``; None for the main agent's own and the manager's), and
    # the one whose event last wrote the status line, which the events box
    # names (``get_status``).
    at_work: str | None = None
    line_by: str | None = None
    # The instance whose view the turn runs in (``process_instance``): its text
    # is the reply and its lines name nobody, as the main agent's.
    viewed: str | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        # Whichever handler writes the status line, it writes the work of
        # the run whose event is being handled.
        if name == "status_line":
            object.__setattr__(self, "line_by", self.__dict__.get("at_work"))
        object.__setattr__(self, name, value)

    def get_status(self) -> str:
        """Return the current status line for the events thinking box.

        A sub-agent run's line is under its name: ``researcher-2 ›
        Calling: web_fetch``. The main agent's is as it is.
        """
        if self.line_by is None:
            return self.status_line
        return f"{self.line_by} › {self.status_line}"


#: The events box's line for a sub-agent run that says how it works now
#: (``AGENT_RUN``), under its name: waiting for a free working slot, waiting
#: on the user, working again.
_RUN_LINES = {
    RUN_QUEUED: "Queued: waiting for a free slot",
    RUN_INPUT_REQUIRED: "Waiting for your answer",
    RUN_RUNNING: "Working...",
}


def _at_work(event: "WorkflowEvent", viewed: str | None = None) -> str | None:
    """The sub-agent run ``event`` is the work of (its instance), or None.

    None for the main agent's own (``root_run``), a depth-0 agent's (a native
    ADK YAML app's transfer target) and the manager's (no run): those lines
    name nobody, as before. None too for the instance in ``viewed``: in its
    view it is the agent the user works with.
    """
    instance = instance_of(getattr(event, "run", None))
    return None if instance == viewed else instance


def _in_view(event: "WorkflowEvent", state: _EventProcessingState) -> bool:
    """Whether ``event`` is the work of the instance whose view the turn runs in."""
    return (
        state.viewed is not None
        and instance_of(getattr(event, "run", None)) == state.viewed
    )


# === Message Processor ===


class MessageProcessor:
    """Processes user messages through the workflow.

    Handles:
    - Event stream processing from workflow
    - Thinking box state management
    - Tool result display
    - User input prompting during workflow
    - Message history tracking

    Example:
        processor = MessageProcessor()

        await processor.process(
            message="Hello",
            workflow_controller=controller,
            ui=session,
            settings=settings,
        )

        # Access history
        for msg in processor.history.get_all():
            print(f"{msg.message_type}: {msg.content}")
    """

    def __init__(self) -> None:
        """Initialize the message processor."""
        self._last_task_progress: str | None = None
        self._task_box: "ThinkingBox | None" = None
        self._last_task_content: str | None = None
        # Held while a tool's question is on screen (see _handle_input).
        self._asking = asyncio.Lock()
        # While a turn this processor draws runs, its question handler: a
        # background run's request asked here goes through it (``ask``).
        self._turn_input: "Callable[[UserInputRequest], Awaitable[str]] | None" = None

    def reset(self) -> None:
        """Forget the conversation's task list: a new one starts without it (``/new``).

        A task box still on screen ends, out of the transcript, and the tasks
        the next turn would draw one again from are dropped.
        """
        box = self._live_task_box()
        if box is not None:
            box.finish(add_to_history=False, echo_to_console=False)
        self._task_box = None
        self._last_task_progress = None
        self._last_task_content = None

    async def ask(
        self,
        request: "UserInputRequest",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
    ) -> str:
        """Ask the user ``request``, which comes from outside the turns this
        processor draws: a background run's (``cli/background_input.py``).

        While a turn of this processor runs (a sub-agent's view following
        that run), it is asked as that turn's own: the events box closes
        for the dialog and comes back after. Else in a dialog of its own,
        one at a time with the turns' questions (``_asking``) and behind any
        other dialog of the session (``dialog_lock``), titled for the run
        that asks (``_prompt_user_input``).

        Returns:
            The user's answer; the dialog's default for Esc (a permission
            prompt's denies the one call, a question's is empty).
        """
        handler = self._turn_input
        if handler is not None:
            return await handler(request)
        async with self._asking:
            async with dialog_lock(ui):
                return await self._prompt_user_input(request, ui, settings.dialog_placement)

    def _live_task_box(self) -> "ThinkingBox | None":
        """The task box, unless there is none or it has ended.

        A box can end without us: the session ends the boxes a handler leaves
        open, and Ctrl+C at an idle prompt clears every box. A write to an
        ended box is dropped (with a logged warning), so it counts as none.
        """
        box = self._task_box
        if box is None or box.is_finished:
            return None
        return box

    async def process(
        self,
        message: str,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        session_id: str | None = None,
    ) -> TurnResult:
        """Process a user message through the workflow.

        Args:
            message: User message to process
            workflow_controller: Controller managing workflow lifecycle
            ui: UI session for output
            settings: Application settings
            usage_tracker: Optional tracker for accumulating LLM token usage
            session_id: Session to run the turn in. Passed explicitly so every
                turn targets the app's durable session rather than the manager's
                fallback (which would collapse unnamed runs into one session).

        Returns:
            The turn's outcome; ``TurnResult.delivered`` is True only when the
            event stream ran to completion.

        Raises:
            asyncio.CancelledError: The user pressed Ctrl+C, which stops the
                request: thinking-prompt cancels the input handler running it.
                ``CANCELLED_LINE`` has been said, once.
        """
        def _source(workflow):
            return workflow.process(
                message=message,
                user_id=settings.default_user,
                session_id=session_id,
            )

        return await self._user_turn(
            _source, workflow_controller, ui, settings, usage_tracker,
            log="handling_message", fields={"message_length": len(message)},
        )

    async def _user_turn(
        self,
        source_factory,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None",
        *,
        log: str,
        fields: dict[str, Any],
        viewed: str | None = None,
        opens: "Callable[[str], Awaitable[None]] | None" = None,
    ) -> TurnResult:
        """What a turn of the user's own does around ``_run_turn``: ``process``,
        ``process_instance`` and ``process_start``.

        Ctrl+C says ``CANCELLED_LINE`` once (``_says_so_when_stopped``). A
        workflow that did not initialize is said and is an ``UNAVAILABLE``
        result; otherwise the user is bound to the log, ``log`` is logged with
        ``fields``, and the turn runs.
        """
        async with _says_so_when_stopped(ui, lambda: _job_manager(workflow_controller)):
            # Wait for initialization if needed
            if not await workflow_controller.ensure_initialized(ui):
                ui.add_error(
                    "Cannot process message - workflow not initialized. "
                    "Please check your API keys (GOOGLE_API_KEY or ANTHROPIC_API_KEY)."
                )
                return TurnResult(
                    TurnStatus.UNAVAILABLE, error="workflow not initialized"
                )

            bind_context(user_id=settings.default_user)
            logger.info(log, **fields)
            return await self._run_turn(
                source_factory, workflow_controller, ui, settings, usage_tracker,
                viewed=viewed, opens=opens,
            )

    async def process_resume(
        self,
        record,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        *,
        claim: "Callable[[], Awaitable[bool]] | None" = None,
    ) -> TurnResult:
        """Resume the agent with a finished long-running job's result.

        Streams ``workflow.resume_with_job_result(record)`` through the exact
        same rendering path as a user turn (events box, tool results, token
        accounting, Ctrl+C).

        Args:
            record: The terminal JobRecord to resume from.
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings.
            usage_tracker: Optional tracker for accumulating LLM token usage.
            claim: Called once the result can reach the agent (the workflow
                is ready and the conversation looked up) and before anything
                is said: the caller claims the job's delivery there
                (``JobManager.begin_resume``), so a request stopped, or a
                workflow found not ready, before it claims nothing. False:
                another delivery has the job, and nothing is said or run.

        Returns:
            The turn's outcome. ``UNAVAILABLE`` when the workflow is not ready,
            the originating conversation is gone, or ``claim`` said no; the
            caller must not record the job as delivered unless
            ``TurnResult.delivered`` is True.

        Raises:
            asyncio.CancelledError: Ctrl+C stopped the request, as it stops a
                user turn, at any stage: the conversation's lookup included.
                ``CANCELLED_LINE`` has been said, once.
        """
        async with _says_so_when_stopped(ui, lambda: _job_manager(workflow_controller)):
            if not await workflow_controller.ensure_initialized(ui):
                return TurnResult(
                    TurnStatus.UNAVAILABLE, error="workflow not initialized"
                )

            workflow = workflow_controller.workflow
            bind_context(user_id=settings.default_user)
            icon = "✓" if record.state.value == "succeeded" else "✗"

            # Resume only if the backend supports it (every manager has a
            # resume_with_job_result, the base's template; supports_job_resume
            # says whether it can run; a workflow object without the flag, no
            # BaseWorkflowManager, by having the method) AND the originating
            # conversation is still available (with session_store='memory' it
            # is gone after a restart, on ADK and Deep Agents alike, and a
            # deleted one is gone too). Otherwise surface a notice — the
            # result stays reachable by job id.
            supported = getattr(workflow, "supports_job_resume", None)
            if supported is None:
                supported = hasattr(workflow, "resume_with_job_result")
            resumable = supported and await workflow.can_resume(record)
            if claim is not None and not await claim():
                return TurnResult(
                    TurnStatus.UNAVAILABLE, error="another delivery has the job"
                )
            if not resumable:
                logger.info(
                    "job_resume_not_resumable",
                    job_id=record.job_id,
                    backend=getattr(workflow, "backend_type", "?"),
                )
                ui.add_message(
                    "system",
                    f"{icon} Background job '{record.name}' finished "
                    f"({record.state.value}) while its conversation was unavailable "
                    f"— fetch the result with /jobs {record.job_id}.",
                )
                return TurnResult(
                    TurnStatus.UNAVAILABLE,
                    error="originating conversation is no longer available",
                )

            logger.info("resuming_job", job_id=record.job_id, state=record.state.value)
            ui.add_message(
                "system",
                f"↻ Background job '{record.name}' finished ({icon} {record.state.value}) "
                "— resuming.",
            )

            def _source(wf):
                return wf.resume_with_job_result(record)

            return await self._run_turn(
                _source, workflow_controller, ui, settings, usage_tracker
            )

    async def process_instance(
        self,
        instance: str,
        message: str,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        session_id: str | None = None,
    ) -> TurnResult:
        """Run the user's line as the next run of a sub-agent, in its view.

        The source is ``workflow.run_instance`` (``started_by: user``). It is
        drawn as a turn is (events box, tool results, token accounting,
        Ctrl+C), but the instance is the agent the user works with: its text
        is the reply and its lines name nobody (``viewed``), and each event of
        its run draws the status bar again, which names its status. A
        follow-up that cannot run is the turn's one ``ERROR``.

        Args:
            instance: The sub-agent instance in view (``researcher-2``).
            message: The user's line.
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings.
            usage_tracker: Optional tracker for accumulating LLM token usage.
            session_id: The conversation, the app's durable session.

        Returns:
            The turn's outcome; ``TurnResult.delivered`` is True only when the
            event stream ran to completion.

        Raises:
            asyncio.CancelledError: Ctrl+C stopped it (the user's stop of the
                run): ``CANCELLED_LINE`` has been said, once.
        """
        def _source(workflow):
            return workflow.run_instance(
                instance,
                message,
                session_id=session_id,
                user_id=settings.default_user,
            )

        return await self._user_turn(
            _source, workflow_controller, ui, settings, usage_tracker, viewed=instance,
            log="handling_instance_message",
            fields={"instance": instance, "message_length": len(message)},
        )

    async def process_start(
        self,
        agent_type: str,
        objective: str,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        session_id: str | None = None,
        *,
        opens: "Callable[[str], Awaitable[None]] | None" = None,
    ) -> TurnResult:
        """Start a new sub-agent instance for the user and draw its first run, in its view.

        The source is ``workflow.start_instance`` (``/agent new``), whose
        first event is the run's ``AGENT_RUN`` start. ``opens`` is called
        with the instance that start names before it is drawn (the view
        opens there), and from then on the run is drawn as
        ``process_instance`` draws one: the instance's text is the reply and
        its lines name nobody. A start that cannot run is the turn's one
        ``ERROR``, and ``opens`` is not called.

        Args:
            agent_type: The type to start.
            objective: The user's objective for it.
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings.
            usage_tracker: Optional tracker for accumulating LLM token usage.
            session_id: The conversation, the app's durable session.
            opens: Called once with the new instance's id (``researcher-2``).

        Returns:
            The turn's outcome; ``TurnResult.delivered`` is True only when the
            event stream ran to completion.

        Raises:
            asyncio.CancelledError: Ctrl+C stopped it (the user's stop of the
                run): ``CANCELLED_LINE`` has been said, once.
        """
        def _source(workflow):
            return workflow.start_instance(
                agent_type,
                objective,
                session_id=session_id,
                user_id=settings.default_user,
            )

        return await self._user_turn(
            _source, workflow_controller, ui, settings, usage_tracker, opens=opens,
            log="handling_instance_start",
            fields={"agent_type": agent_type, "objective_length": len(objective)},
        )

    async def process_follow(
        self,
        instance: str,
        events: Any,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
    ) -> TurnResult:
        """Show a background run in its instance's view as it goes.

        The source is the run's own events (``RunEvents.follow``: what it
        reported so far, then each event as it comes, until it ends), drawn
        as ``process_instance`` draws a run: the instance's text is the
        reply, its lines name nobody (``viewed``), and a request of the run
        shows as this turn's (``ask``). Its tokens are the ledger's, not the
        status bar's counter (no usage tracker). A cancel stops the showing,
        not the run, and says nothing: the caller does.

        Args:
            instance: The sub-agent instance in view (``researcher-2``).
            events: Its background run's events (a ``RunEvents``).
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings.

        Returns:
            The outcome once the run has ended.
        """
        logger.info("following_background_run", instance=instance)
        return await self._run_turn(
            lambda workflow: events.follow(), workflow_controller, ui, settings, None,
            viewed=instance,
        )

    async def process_notice(
        self,
        text: str,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        session_id: str | None = None,
    ) -> TurnResult:
        """Tell the main agent what the user did in a sub-agent's view.

        A notice the user did not type (``view_notice``): the source is
        ``workflow.tell_root``, a turn of the main agent whose input is
        ``text``, drawn as a job's notice turn is (its reply is the reply).

        Args:
            text: The notice.
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings.
            usage_tracker: Optional tracker for accumulating LLM token usage.
            session_id: The conversation, the app's durable session.

        Returns:
            The turn's outcome; ``UNAVAILABLE`` when the workflow is not ready.

        Raises:
            asyncio.CancelledError: Ctrl+C stopped it, as it stops a turn:
                ``CANCELLED_LINE`` has been said, once.
        """
        async with _says_so_when_stopped(ui, lambda: _job_manager(workflow_controller)):
            if not await workflow_controller.ensure_initialized(ui):
                return TurnResult(
                    TurnStatus.UNAVAILABLE, error="workflow not initialized"
                )

            bind_context(user_id=settings.default_user)
            logger.info("handling_notice", notice_length=len(text))

            def _source(workflow):
                return workflow.tell_root(
                    text, session_id=session_id, user_id=settings.default_user
                )

            return await self._run_turn(
                _source, workflow_controller, ui, settings, usage_tracker
            )

    async def process_background(
        self,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        session_id: str | None = None,
    ) -> TurnResult:
        """Tell the main agent its background sub-agents ended, as a notice turn.

        The source is ``workflow.tell_background``: one turn of the main
        agent on the notice of every background run of the conversation that
        ended untold, drawn as ``process_notice``'s, after a line naming them
        (``BACKGROUND_TELLING``).

        Args:
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings.
            usage_tracker: Optional tracker for accumulating LLM token usage.
            session_id: The conversation, the app's durable session.

        Returns:
            The turn's outcome; ``UNAVAILABLE`` when the workflow is not
            ready or no run waits to be told.

        Raises:
            asyncio.CancelledError: Ctrl+C stopped it, as it stops a turn:
                ``CANCELLED_LINE`` has been said, once.
        """
        async with _says_so_when_stopped(ui, lambda: _job_manager(workflow_controller)):
            if not await workflow_controller.ensure_initialized(ui):
                return TurnResult(
                    TurnStatus.UNAVAILABLE, error="workflow not initialized"
                )
            workflow = workflow_controller.workflow
            untold = workflow.untold_background(session_id, settings.default_user)
            if not untold:
                return TurnResult(TurnStatus.UNAVAILABLE, error="nothing to tell")

            bind_context(user_id=settings.default_user)
            logger.info("handling_background_notice", runs=len(untold))
            runs = ", ".join(f"{record.ref.instance} ({record.status})" for record in untold)
            line = BACKGROUND_TELLING_ONE if len(untold) == 1 else BACKGROUND_TELLING
            ui.add_message("system", line.format(runs=runs))

            def _source(workflow):
                return workflow.tell_background(
                    session_id=session_id, user_id=settings.default_user
                )

            return await self._run_turn(
                _source, workflow_controller, ui, settings, usage_tracker
            )

    async def process_compact(
        self,
        focus: str | None,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        session_id: str | None = None,
    ) -> "CompactResult | None":
        """Summarize the conversation now (``/compact [focus]``), as a turn runs.

        The workflow's ``compact`` is the turn's event source
        (``_compacting``), so the events box, its status line ("Summarizing
        the earlier conversation…" while the summary is written), the token
        counts, the status bar and Ctrl+C are a turn's. What the summary did
        is its ``CONTEXT_TRIMMED`` warning ("Context summarized: …"), said
        here when the backend reported none. The summary's usage adds to the
        totals but never moves ``ctx``: its prompt is the history it
        condenses, and the next turn's call shows the smaller context.

        The caller holds the app's turn lock; the manager takes its own turn
        admission too, so it never runs beside a turn or a job's resume.

        Args:
            focus: What the summary should keep above all, if anything.
            workflow_controller: Controller managing workflow lifecycle.
            ui: UI session for output.
            settings: Application settings (``default_user``).
            usage_tracker: Optional tracker for accumulating LLM token usage.
            session_id: The conversation, the app's durable session.

        Returns:
            What the summary did; None when nothing was summarized. Then it
            says why: ``NOTHING_TO_SUMMARIZE``, ``COMPACT_NOT_SUPPORTED``, or
            ``"Could not summarize: <error>"`` once when the summary failed
            (the error's type when it has no words).

        Raises:
            asyncio.CancelledError: Ctrl+C stopped it, as it stops a turn:
                ``CANCELLED_LINE`` has been said, once, and nothing was
                written.
        """
        async with _says_so_when_stopped(ui):
            if not await workflow_controller.ensure_initialized(ui):
                ui.add_error(
                    "Cannot summarize - workflow not initialized. "
                    "Please check your API keys (GOOGLE_API_KEY or ANTHROPIC_API_KEY)."
                )
                return None
            workflow = workflow_controller.workflow
            if not getattr(workflow, "supports_compact", False):
                ui.add_warning(COMPACT_NOT_SUPPORTED)
                return None

            bind_context(user_id=settings.default_user)
            logger.info("handling_compact", focus=focus is not None)
            session = workflow.session_ref(session_id, settings.default_user)
            outcome: dict = {}

            def _source(wf):
                return _compacting(wf, session, focus, outcome)

            turn = await self._run_turn(
                _source, workflow_controller, ui, settings, usage_tracker
            )

            error = outcome.get("error")
            if isinstance(error, NotImplementedError):
                ui.add_warning(COMPACT_NOT_SUPPORTED)
                return None
            if error is not None:
                logger.info(
                    "compact_failed", error_type=type(error).__name__,
                    error=truncate(str(error), 500),
                )
                ui.add_error(f"Could not summarize: {str(error) or type(error).__name__}")
                return None
            result = outcome.get("result")
            if result is None:
                if turn.delivered:
                    ui.add_message("system", NOTHING_TO_SUMMARIZE)
                return None
            if not outcome.get("reported"):
                ui.add_warning(_trimmed_warning({
                    "source": "compact",
                    "messages_summarized": result.messages_summarized,
                    "tokens_before": result.tokens_before,
                    "tokens_after": result.tokens_after,
                }))
            return result

    async def _run_turn(
        self,
        source_factory,
        workflow_controller: "WorkflowController",
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        usage_tracker: "UsageTracker | None" = None,
        *,
        viewed: str | None = None,
        opens: "Callable[[str], Awaitable[None]] | None" = None,
    ) -> TurnResult:
        """Drive one turn from an event-source factory through the UI.

        Shared by ``process`` (user message), ``process_resume`` (job
        result), ``process_instance`` (a sub-agent's run in its view, whose
        instance is ``viewed``), ``process_start`` (a new instance's first
        run, viewed once ``opens`` was told the instance its first
        ``AGENT_RUN`` start names, before that start is drawn) and
        ``process_notice``.
        ``source_factory(workflow)`` returns the WorkflowEvent async
        generator to consume; everything else (events box, HITL callback,
        Ctrl+C cancel, rate-limit retry, token accounting) is identical.

        The event source is invoked **exactly once**. The harness never replays
        a turn: ADK accepts and persists the input (the user message, or a
        resumed ``FunctionResponse``) into the session while setting up the
        invocation — before the first event is yielded — so there is no point
        at which re-running ``source_factory`` is side-effect free. Even a 429
        on the first model call leaves that input in the session, and a replay
        would duplicate the turn and repeat any tool calls it made.

        Retrying belongs at the provider/model-client boundary, which can
        prove nothing was accepted: on ADK, Gemini's ``HttpRetryOptions``
        (configured in ``workflow/adk/model_factory.py``) retry transient 5xx
        inside the client, and the Anthropic and OpenAI clients retry per
        ``retry_max_attempts``.
        A rate limit that still surfaces here fails the turn explicitly,
        whether the backend reports it as its turn's ``ERROR`` (ADK, Deep
        Agents) or raises it (an app's own manager, LangGraph).

        A cancel of this coroutine stops the request the agent is processing:
        the user's Ctrl+C (thinking-prompt cancels the input handler's task,
        and every request runs inside the handler: user turns, then job-resume
        turns), or the session ending. The cancel reaches the consumer task,
        which is awaited to completion **before** the HITL callback and turn
        state are torn down — otherwise a tool could still be running, and
        asking for input, with nothing left to answer it. The boxes the
        request's processing opened end with it, out of the transcript, and
        the cancel is re-raised; the request (``process`` /
        ``process_resume``) says ``CANCELLED_LINE`` once. A question whose
        asking task alone is cancelled (a sub-agent run stopped by its limit,
        its parent or the user while its prompt is on screen) has its dialog
        withdrawn, and the turn goes on with its events box back.

        Errors reported as ``EventType.ERROR`` are rendered as they arrive. A
        recoverable one is a warning and the stream decides the outcome; a
        non-recoverable one makes the turn ``FAILED`` (``delivered`` False)
        even if the stream then ends normally, so a caller owning durable
        state does not record a failed delivery as delivered.

        Returns:
            The turn's outcome as a :class:`TurnResult`. ``partial`` reports
            whether the turn had already emitted output or run a tool.
        """
        from agentic_cli.workflow.events import EventType

        state = _EventProcessingState(
            usage_tracker=usage_tracker,
            workflow_controller=workflow_controller,
            viewed=viewed,
        )
        workflow = workflow_controller.workflow
        dispatch = self._get_event_dispatch()

        # Cold start: recreate the task box from the tasks it showed when the
        # last turn ended it (see the finally below), drawn as it drew them.
        if self._live_task_box() is None and self._last_task_progress is not None:
            self._task_box = ui.start_thinking(
                title="Tasks",
                order=100,
                content_format="ansi",
                overflow="head",  # a long list keeps its first tasks in view
            )
            self._task_box.append(_richify_task_display(self._last_task_progress))

        # Events thinking box context — tracks the per-invocation events box.
        # This is a callback-driven box (no append/clear), only the callback
        # (state.get_status) drives its display.
        events_ctx: "ThinkingBox | None" = None

        def _finish_events_box() -> None:
            """Finish the events box if it is open. Idempotent by construction.

            Every path goes through this, so a box is finished exactly once:
            reopening one that was already closed (or closing one twice) is
            visible to the user as a stray or duplicated panel. Its status
            lines stay out of the transcript.
            """
            nonlocal events_ctx
            if state.thinking_started and events_ctx is not None:
                events_ctx.finish(add_to_history=False, echo_to_console=False)
            events_ctx = None
            state.thinking_started = False

        def _open_events_box() -> None:
            nonlocal events_ctx
            events_ctx = ui.start_thinking(state.get_status, content_format="ansi")
            state.thinking_started = True

        # Set once the turn is over: a request asked through it from outside
        # (``ask``) whose dialog outlives it brings no events box back.
        turn_over = False

        # Set up direct callback so HITL tools can prompt the user without
        # deadlocking the workflow runner.
        async def _handle_input(request: "UserInputRequest") -> str:
            # One question at a time: thinking-prompt shows one dialog and
            # raises on a second, and two tool calls of one step can ask at
            # once (ADK gathers a step's calls), so the second would fail, a
            # permission prompt as a denial the user never saw.
            async with self._asking:
                _finish_events_box()
                # The events box comes back after the answer. A dialog that
                # raises because the turn is unwinding (Ctrl+C, or the dialog
                # failed) leaves it closed: reopened then, it would be a
                # panel on screen that nothing downstream will ever finish.
                # A cancel of the asking task alone (below) is no unwinding.
                # The placement is read now: /settings may have changed it
                # since the session started with its own.
                try:
                    # Behind any dialog a command has open (a view's run
                    # asks while the prompt takes commands).
                    async with dialog_lock(ui):
                        response = await self._prompt_user_input(
                            request, ui, settings.dialog_placement
                        )
                except asyncio.CancelledError:
                    # The asking task alone was stopped (a sub-agent run's
                    # limit, its parent, the user), not the turn: the dialog
                    # is withdrawn and the turn goes on, so its box comes back.
                    if proc_task is not None and not proc_task.cancelling() and not turn_over:
                        _open_events_box()
                    raise
                if not turn_over:
                    _open_events_box()
                return response

        # The callback is context-local, so installing and clearing it here
        # affects only this turn; no token round-trip is needed (and a manager
        # implementing the older no-argument clear stays compatible).
        workflow.set_input_callback(_handle_input)
        outer_input, self._turn_input = self._turn_input, _handle_input
        result = TurnResult(TurnStatus.FAILED, error="turn did not run")
        proc_task: "asyncio.Task[None] | None" = None
        try:
            try:
                _open_events_box()

                # Consume the event stream in a task of its own. Awaiting it
                # passes a cancel of this coroutine (Ctrl+C) on to it, and
                # returns once it has unwound. The stream is closed in that
                # task however it ends (a handler that raises, a cancel while
                # one waits): left to the loop's finalizer, it would reset
                # the turn's ContextVars from another context, which fails.
                async def _consume() -> None:
                    try:
                        async with aclosing(source_factory(workflow)) as events:
                            async for event in events:
                                if (
                                    opens is not None
                                    and state.viewed is None
                                    and event.type is EventType.AGENT_RUN
                                    and event.metadata.get("status") == RUN_STARTED
                                ):
                                    # A start's run, named: its view opens here.
                                    state.viewed = instance_of(event.run)
                                    if state.viewed is not None:
                                        await opens(state.viewed)
                                handler = dispatch.get(event.type)
                                if handler is not None:
                                    state.at_work = _at_work(event, state.viewed)
                                    await handler(
                                        self, event, state, ui, settings, workflow
                                    )
                    except Exception:
                        if not asyncio.current_task().cancelling():
                            raise
                        # Ctrl+C, and the stream failed as it closed (its
                        # own cleanup raised): the request was stopped, so
                        # the turn ends cancelled, "Operation cancelled..."
                        # said once, rather than as a "Workflow error". The
                        # close error is for the log.
                        logger.debug("turn_stream_close_failed", exc_info=True)
                        raise asyncio.CancelledError from None

                proc_task = asyncio.create_task(_consume())
                await proc_task

                # Finish events box only (don't add status to history)
                _finish_events_box()

                # Ensure final token counts are reflected in status bar
                workflow_controller.update_status_bar(ui)

                if state.fatal_error is not None:
                    # The stream ended, but it reported a failure. Never
                    # "delivered".
                    logger.info("turn_failed_by_error_event")
                    result = TurnResult(
                        TurnStatus.FAILED,
                        error=state.fatal_error,
                        partial=state.side_effects_seen,
                    )
                else:
                    logger.debug("message_handled_successfully")
                    result = TurnResult(TurnStatus.COMPLETED)

            except asyncio.CancelledError:
                # The request was stopped. The boxes its processing opened end
                # with it, out of the transcript (the session would end them
                # into it, for a repaint to print). The request says the line,
                # also with a question on screen, when no box is open and the
                # session would say nothing.
                _finish_events_box()
                task_box = self._live_task_box()
                if task_box is not None:
                    task_box.finish(add_to_history=False, echo_to_console=False)
                # The next turn starts without a task box.
                self._task_box = None
                self._last_task_content = None
                workflow_controller.update_status_bar(ui)
                logger.debug("turn_cancelled", partial=state.side_effects_seen)
                raise

            except Exception as e:
                _finish_events_box()

                from agentic_cli.workflow.retry import is_rate_limit_error

                if is_rate_limit_error(e):
                    logger.info("turn_rate_limited", partial=state.side_effects_seen)
                    ui.add_error(_rate_limited(str(e)))
                elif isinstance(e, ConversationChangedError):
                    ui.add_error(_conversation_changed(str(e)))
                else:
                    ui.add_error(f"Workflow error: {e}")
                result = TurnResult(
                    TurnStatus.FAILED,
                    error=str(e),
                    partial=state.side_effects_seen,
                )
        finally:
            # Settle the consumer *first*: tearing the callback down under a
            # live tool would strand a HITL prompt.
            await self._settle(proc_task)
            # Then close whatever is still open: each path above closes its
            # own, but a BaseException that is not a cancel (KeyboardInterrupt)
            # takes none of them, and a box left open outlives the turn.
            turn_over = True
            self._turn_input = outer_input
            _finish_events_box()
            workflow.clear_input_callback()
            # The task box ends with the turn, out of the transcript: the
            # session would end a box the turn leaves open into it, unseen
            # (with echo_thinking off), for a repaint to print. Cache its
            # plain-text content (not the richified ANSI it shows) for the
            # next turn's cold start.
            task_box = self._live_task_box()
            self._last_task_progress = (
                self._last_task_content if task_box is not None else None
            )
            if task_box is not None:
                task_box.finish(add_to_history=False, echo_to_console=False)
            self._task_box = None
        return result

    @staticmethod
    async def _settle(proc_task: "asyncio.Task[None] | None") -> None:
        """Ensure the consumer task is finished before the turn is torn down.

        A no-op on every path ``_run_turn`` takes today: awaiting the task
        settles it, a cancel included. It is the backstop for a turn torn down
        while its consumer still runs, which would keep consuming the
        workflow generator after its owner is gone.

        Uses ``asyncio.wait`` rather than awaiting the task, so neither the
        task's ``CancelledError`` nor its exception is re-raised out of a
        ``finally`` block — the original outcome must survive.
        """
        if proc_task is None or proc_task.done():
            MessageProcessor._retrieve_exception(proc_task)
            return
        proc_task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.wait({proc_task})
        MessageProcessor._retrieve_exception(proc_task)

    @staticmethod
    def _retrieve_exception(proc_task: "asyncio.Task[None] | None") -> None:
        """Mark a finished task's exception retrieved (no 'never retrieved' log)."""
        if proc_task is None or not proc_task.done() or proc_task.cancelled():
            return
        with suppress(asyncio.InvalidStateError):
            proc_task.exception()

    async def _prompt_user_input(
        self,
        request: "UserInputRequest",
        ui: "ThinkingPromptSession",
        placement: "Placement",
    ) -> str:
        """Prompt user for input requested by a tool.

        A choice is a dropdown and a confirmation a yes/no question; any
        other request is free text, in a dialog with one text field and OK
        and Cancel.

        A sub-agent run's request (``request.run``) names it: a permission
        prompt is titled ``researcher-2 · Permission`` (its text already
        opens with who wants the tool), a question ``researcher-2 asks``, its
        text opening ``researcher-2 (researcher, run 1) asks:``. The root's
        are titled after the tool, as they always were.

        Args:
            request: The user input request from the tool.
            ui: UI session for prompting.
            placement: Where the dialog is drawn, ``"box"`` or ``"inline"``
                (the ``dialog_placement`` setting).

        Returns:
            User's response string ("" for a cancelled free-text question).
        """
        from agentic_cli.workflow.agents.runs import run_label
        from agentic_cli.workflow.events import InputType
        from agentic_cli.workflow.permissions.prompt import is_permission_request

        tool_name = request.tool_name or "Tool"
        title = f"{tool_name} - Input Required"
        confirm_title = f"{tool_name} - Confirmation"
        text = request.prompt
        # A consumer may be handed a request built without the field (a
        # workflow of its own, a duck-typed one): it is the root's.
        run = getattr(request, "run", None)
        asking = run_label(run)
        if asking is not None:
            if is_permission_request(request):
                title = confirm_title = f"{run.instance} · Permission"
            else:
                title = confirm_title = f"{run.instance} asks"
                text = f"{asking} asks:\n\n{request.prompt}"

        if request.input_type == InputType.CHOICE and request.choices:
            result = await ui.dropdown_dialog(
                title=title,
                text=text,
                options=request.choices,
                default=request.default,
                placement=placement,
            )
            return result or (request.default or "")

        elif request.input_type == InputType.CONFIRM:
            result = await ui.yes_no_dialog(
                title=confirm_title,
                text=text,
                placement=placement,
            )
            return "yes" if result else "no"

        else:
            dialog = Dialog(
                title=title,
                body=text,
                buttons=[ButtonConfig("OK", result=True), ButtonConfig("Cancel")],
                fields=[
                    TextField(
                        "answer",
                        "Answer",
                        description=ANSWER_HINT,
                        default=request.default or "",
                        edit_width=60,
                    )
                ],
                placement=placement,
            )
            # OK returns True; Cancel and Escape return None.
            if not await ui.show_dialog(dialog):
                return ""
            return dialog.values["answer"]

    # === Event handler methods ===

    async def _handle_text(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle TEXT events — stream response to console.

        Only the main agent replies to the user. A sub-agent's text (marked
        ``metadata["subagent"]`` by the backend) is its work, which its parent
        reads as a tool result: it becomes the events box's status line,
        under its run's name (``researcher-2 › …``, ``get_status``), or its
        agent's when the event names no run, and is no part of the reply. In a
        sub-agent's view the instance in view replies (``_in_view``).
        """
        # Text is already on screen, or in the durable session: replaying the
        # turn would emit it twice.
        state.side_effects_seen = True
        if event.metadata.get("subagent") and not _in_view(event, state):
            line = next(
                (line.strip() for line in event.content.splitlines() if line.strip()), ""
            )
            if state.at_work is not None:
                state.status_line = truncate(line, _SUBAGENT_LINE)
            else:
                agent = event.metadata.get("agent") or "sub-agent"
                state.status_line = truncate(f"{agent}: {line}", _SUBAGENT_LINE)
            return
        ui.add_response(event.content, markdown=True)
        state.response_content.append(event.content)

    async def _handle_error(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle ERROR events — render, and fail the turn unless recoverable.

        ``WorkflowEvent.error(..., recoverable=True)`` means the backend
        handled it and is carrying on (a retried tool, a degraded feature): it
        is surfaced as a warning and the stream still decides the outcome.
        Anything else is a failure the caller must see in the ``TurnResult``,
        because a background-job coordinator keys durable state off
        ``delivered`` — an unrendered, unreported error was recorded as a
        successful delivery. A failed turn's one ``ERROR``
        (``WorkflowEvent.turn_failed``, the backends' contract) is said as a
        turn that raised it is: a provider's rate limit (``rate_limited``)
        as "Rate limited: …", a conversation another process changed with
        what to do next.
        """
        recoverable = bool(event.metadata.get("recoverable", False))
        code = event.metadata.get("error_code")
        suffix = f" [{code}]" if code else ""
        if recoverable:
            ui.add_warning(f"{event.content}{suffix}")
            state.status_line = f"! {event.content}"
            logger.warning("workflow_error_event", recoverable=True, code=code)
            return

        # The error box is the report: the log records it at info, since a
        # line at the default level (warning) prints over the prompt beside it.
        if event.metadata.get("rate_limited"):
            ui.add_error(_rate_limited(event.content))
            logger.info("turn_rate_limited", partial=state.side_effects_seen)
        else:
            if code == ConversationChangedError.__name__:
                ui.add_error(_conversation_changed(event.content))
            else:
                ui.add_error(f"{event.content}{suffix}")
            logger.info(
                "workflow_error_event",
                recoverable=False,
                code=code,
                error_type=event.metadata.get("error_type"),
            )
        state.status_line = f"x {event.content}"
        if state.fatal_error is None:
            # Keep the first: later ones are usually the cascade.
            state.fatal_error = event.content

    async def _handle_thinking(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle THINKING events — update status, optionally display."""
        state.status_line = "Thinking..."
        if settings.verbose_thinking:
            ui.add_message("system", event.content)
        state.thinking_content.append(event.content)

    async def _handle_tool_call(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle TOOL_CALL events — update status line."""
        tool_name = event.metadata.get("tool_name", "unknown")
        state.status_line = f"Calling: {tool_name}"
        # A tool ran; the turn is no longer safe to replay wholesale.
        state.side_effects_seen = True
        # For the stateful executor, show the code being run (syntax-highlighted,
        # first N lines) so the run is visible, not just a status blip.
        if tool_name == "sandbox_execute":
            from agentic_cli.cli.sandbox_render import render_sandbox_code

            code = (event.metadata.get("tool_args") or {}).get("code", "")
            block = render_sandbox_code(code)
            if block is not None:
                ui.add_rich(block)

    async def _handle_tool_result(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle TOOL_RESULT events — display result summary.

        A sub-agent run's result is under its name, as its status line is:
        ``+ researcher-2 › web_fetch: …``.
        """
        state.side_effects_seen = True
        tool_name = event.metadata.get("tool_name", "unknown")
        success = event.metadata.get("success", True)
        icon = "+" if success else "x"
        # The stateful executor gets a single combined message: a +/x header with
        # the run's output indented under a ╰ marker (mirrors the code block).
        if tool_name == "sandbox_execute":
            from agentic_cli.cli.sandbox_render import render_sandbox_result

            result = event.metadata.get("result")
            result_dict = result if isinstance(result, dict) else {}
            state.status_line = f"{icon} {tool_name}"
            ui.add_rich(render_sandbox_result(result_dict, success=success))
            return
        lines = event.content.split("\n")
        first_line = lines[0]
        state.status_line = f"{icon} {tool_name}: {first_line}"
        style = "green" if success else "red"
        # Tool names and output are data: escape them, or a path such as
        # "notes[/draft].md" is parsed as a closing tag (MarkupError, failing
        # the turn after the tool already ran) and "[bold]" text restyles it.
        from rich.markup import escape

        by = f"{escape(state.at_work)} › " if state.at_work else ""
        display = (
            f"[{style}]{icon}[/{style}] {by}{escape(tool_name)}: {escape(first_line)}"
        )
        if len(lines) > 1:
            display += "\n" + escape("\n".join(lines[1:]))
        ui.add_rich(display)
        if tool_name in _MEMORY_WRITES and success:
            # A memory is read in every later conversation: each write is shown.
            result = event.metadata.get("result")
            if isinstance(result, dict) and result.get("success") and isinstance(result.get("message"), str):
                ui.add_success(result["message"])

    async def _handle_code_execution(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle CODE_EXECUTION events — update status with result preview."""
        result_preview = (
            event.content[:40] + "..."
            if len(event.content) > 40
            else event.content
        )
        state.status_line = f"Result: {result_preview}"

    async def _handle_executable_code(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle EXECUTABLE_CODE events — update status with language."""
        lang = event.metadata.get("language", "python")
        state.status_line = f"Running {lang} code..."

    async def _handle_file_data(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle FILE_DATA events — update status with filename."""
        state.status_line = f"File: {event.content}"

    async def _handle_task_progress(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle TASK_PROGRESS events — manage a separate task thinking box."""
        progress = event.metadata.get("progress", {})
        total = progress.get("total", 0)
        completed = progress.get("completed", 0)

        box = self._live_task_box()

        # Destroy box when tasks are cleared or all complete
        if total == 0 or completed >= total:
            if self._task_box is not None:
                if box is not None:
                    box.finish(add_to_history=False, echo_to_console=False)
                self._task_box = None
                self._last_task_content = None
            # Update events box status line
            current_task = event.metadata.get("current_task_description")
            if current_task:
                state.status_line = f"Working on: {current_task}"
            return

        # Create task box on first progress event with work remaining, or
        # when the last one ended
        new_box = box is None
        if new_box:
            box = self._task_box = ui.start_thinking(
                title=f"Tasks: {completed}/{total}",
                order=100,
                content_format="ansi",
                overflow="head",  # a long list keeps its first tasks in view
            )
        else:
            # Update title on existing box
            box.set_title(f"Tasks: {completed}/{total}")

        # Deduplicate: skip content update if unchanged (a new box has none)
        if event.content and (new_box or event.content != self._last_task_content):
            self._last_task_content = event.content
            box.clear()
            box.append(_richify_task_display(event.content))

        # Update events box status line
        current_task = event.metadata.get("current_task_description")
        if current_task:
            state.status_line = f"Working on: {current_task}"

    async def _handle_context_trimmed(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle CONTEXT_TRIMMED events — count them and say what happened.

        A summary (in a turn, or ``/compact``) says how many messages it stands
        for and the conversation's size before and after; a request trimmed to
        fit the window says how many earlier turns it left out. Any other
        source reads as before. A sub-agent's own context (an agent other than
        the manager's ``root_agent_name``) is named first, the text lowercased
        after it: "researcher: context summarized: …".
        """
        if state.usage_tracker is not None:
            state.usage_tracker.context_trimmed_count += 1
        warning = _trimmed_warning(event.metadata)
        agent = event.metadata.get("agent")
        root = getattr(workflow, "root_agent_name", None)
        if agent is not None and root is not None and agent != root:
            warning = f"{agent}: {warning[0].lower()}{warning[1:]}"
        ui.add_warning(warning)

    async def _handle_context_summarizing(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle CONTEXT_SUMMARIZING events — the events box says so, nothing printed.

        A summary call can take a while; the status line says why the turn
        waits. What the summary did comes after it, as CONTEXT_TRIMMED.
        """
        state.status_line = event.content

    async def _handle_agent_run(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle AGENT_RUN events — a run that waits, or works again, says so in the events box.

        Under the run's name: ``queued`` (waiting for a free working slot),
        ``input_required`` (waiting on the user) and ``running`` each write
        the line (``_RUN_LINES``); a run's start and end write none, nor is
        anything printed (``/agents`` lists the runs). In a sub-agent's view
        each event of the instance's run draws the status bar again: it names
        the instance's status.
        """
        line = _RUN_LINES.get(event.metadata.get("status"))
        if line is not None:
            state.status_line = line
        if _in_view(event, state) and state.workflow_controller is not None:
            state.workflow_controller.update_status_bar(ui)

    async def _handle_llm_usage(
        self,
        event: "WorkflowEvent",
        state: _EventProcessingState,
        ui: "ThinkingPromptSession",
        settings: "BaseSettings",
        workflow: object,
    ) -> None:
        """Handle LLM_USAGE events — accumulate token counts and refresh status bar.

        A summary's own usage ends its "Summarizing…" line: the answer's
        model call runs next and reports nothing until it is done. A smaller
        prompt than the last is no trim: a summary or a trimmed request
        reports itself (CONTEXT_TRIMMED).
        """
        if event.metadata.get("purpose") == "summarization":
            state.status_line = "Processing..."
        if state.usage_tracker is not None:
            state.usage_tracker.record(event.metadata)

        if state.workflow_controller is not None:
            state.workflow_controller.update_status_bar(ui)

    # === Dispatch table ===

    _EVENT_DISPATCH: ClassVar[dict | None] = None

    @classmethod
    def _get_event_dispatch(cls) -> dict:
        """Get or build the EventType → handler dispatch table."""
        if cls._EVENT_DISPATCH is None:
            from agentic_cli.workflow import EventType

            cls._EVENT_DISPATCH = {
                EventType.TEXT: cls._handle_text,
                EventType.ERROR: cls._handle_error,
                EventType.THINKING: cls._handle_thinking,
                EventType.TOOL_CALL: cls._handle_tool_call,
                EventType.TOOL_RESULT: cls._handle_tool_result,
                EventType.CODE_EXECUTION: cls._handle_code_execution,
                EventType.EXECUTABLE_CODE: cls._handle_executable_code,
                EventType.FILE_DATA: cls._handle_file_data,
                EventType.TASK_PROGRESS: cls._handle_task_progress,
                EventType.CONTEXT_TRIMMED: cls._handle_context_trimmed,
                EventType.CONTEXT_SUMMARIZING: cls._handle_context_summarizing,
                EventType.LLM_USAGE: cls._handle_llm_usage,
                EventType.AGENT_RUN: cls._handle_agent_run,
            }
        return cls._EVENT_DISPATCH
