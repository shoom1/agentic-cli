"""Workflow controller for managing workflow lifecycle.

This module provides the WorkflowController class that encapsulates
the complex async lifecycle of workflow manager initialization,
including background init, readiness checking, and reinitialization.

The factory function ``create_workflow_manager_from_settings()`` now
lives in ``workflow.factory``; it is re-exported here for backward
compatibility.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from enum import Enum
from typing import TYPE_CHECKING, AsyncIterator

from agentic_cli.logging import Loggers
from agentic_cli.workflow.agents.policy import as_policy

# Re-export the factory for backward compatibility
from agentic_cli.workflow.factory import create_workflow_manager_from_settings  # noqa: F401
from agentic_cli.workflow.factory import orchestrator_of
from agentic_cli.workflow.settings import OrchestratorType

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from agentic_cli.cli.usage_tracker import UsageTracker
    from agentic_cli.config import BaseSettings
    from agentic_cli.workflow.agents.policy import SubAgentPolicy
    from agentic_cli.workflow.base_manager import BaseWorkflowManager
    from agentic_cli.workflow.config import AgentConfig
    from agentic_cli.workflow.events import UserInputRequest
    from agentic_cli.workflow.sessions import RunRef, SessionRef
    from thinking_prompt import ThinkingPromptSession

logger = Loggers.cli()

#: An app's approver of background runs' requests: how it asks, and how it
#: says the user can be asked (``set_background_input``).
_Approver = tuple[
    "Callable[[UserInputRequest], Awaitable[str]]",
    "Callable[[UserInputRequest], Awaitable[None]]",
]

#: The backends a manager's ``backend_type`` may name.
_ORCHESTRATORS = frozenset(o.value for o in OrchestratorType)


def _main_model(workflow: "BaseWorkflowManager") -> str:
    """The model the status bar names: the main agent's, whose context ``ctx`` shows.

    The root agent's own resolved model when the manager has one (the root may
    run on a model of its own, through ``AgentConfig.model`` or a role), else
    the default model: before initialization, on LangGraph, for a native ADK
    YAML app whose root's model did not resolve (its other agents' do), or
    for an application's manager without ``root_agent_name``.
    """
    root = getattr(workflow, "root_agent_name", None)
    models = getattr(workflow, "agent_models", None) or {}
    model = models.get(root) if isinstance(root, str) else None
    return str(model.ref) if model is not None else workflow.model


class WorkflowState(str, Enum):
    """Lifecycle state of a :class:`WorkflowController`.

    Derived from the controller's internals rather than stored, so the reported
    state can never drift from reality:

    - ``UNINITIALIZED`` — no init attempted (or none since the last failure was
      cleared).
    - ``INITIALIZING`` — a background init task is in flight.
    - ``READY`` — a manager finished ``initialize_services()`` and is published.
    - ``FAILED`` — the last init attempt raised; ``init_error`` holds it.
      ``start_background_init()`` clears it and retries.
    - ``CLOSED`` — ``close()`` ran; the controller is terminal.
    """

    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    READY = "ready"
    FAILED = "failed"
    CLOSED = "closed"


class _Construction:
    """A manager being built in the init executor, settled exactly once.

    The worker thread cannot be cancelled, so whoever stops waiting for it must
    still take responsibility for what it eventually returns. ``claim()`` is the
    single-shot token that decides who does: shutdown if it gets there first,
    otherwise the future's done-callback.
    """

    __slots__ = ("future", "_settled")

    def __init__(self, future: "asyncio.Future") -> None:
        self.future = future
        self._settled = False

    def claim(self) -> bool:
        """Take responsibility for the result. True for exactly one caller."""
        if self._settled:
            return False
        self._settled = True
        return True

    def release(self) -> None:
        """Give the claim back, for a claimer that could not finish.

        A settler cancelled between claiming and releasing the manager would
        otherwise strand it: the claim is single-shot, so nobody else — not
        even the future's own callback — could take over.
        """
        self._settled = False


class WorkflowController:
    """Manages the workflow manager lifecycle.

    Encapsulates:
    - Background initialization in ThreadPoolExecutor, single-flight: repeated
      ``start_background_init()`` calls join the in-flight attempt instead of
      building a second manager
    - Readiness checking (blocking and non-blocking); the manager is published
      only after ``initialize_services()`` succeeds, so ``is_ready`` implies a
      fully-initialized manager and never masks ``init_error``
    - Reinitialization when model/settings change, in place: a model switch
      never changes the backend
    - The backend it runs (``backend``): the settings' orchestrator at its
      first start, then the one ``switch_backend`` chose (a new conversation
      on another backend: a conversation never changes backend). A switch
      initializes the replacement first, swaps atomically, then cleans up
      the old manager
    - ``close()``: idempotent shutdown — cancels pending init, shuts down the
      init executor, and cleans up the live manager; invoked on app exit via
      ``background_init()``

    Example:
        controller = WorkflowController(
            agent_configs=configs,
            settings=settings,
        )
        await controller.start_background_init()

        # Later, when needed:
        if await controller.ensure_initialized(ui):
            workflow = controller.workflow
            async for event in workflow.process(message, user_id):
                ...
    """

    def __init__(
        self,
        agent_configs: list["AgentConfig"],
        settings: "BaseSettings",
        *,
        subagents: "SubAgentPolicy | None" = None,
    ) -> None:
        """Initialize the workflow controller.

        Args:
            agent_configs: List of agent configurations for the workflow
            settings: Application settings instance
            subagents: The sub-agent policy every manager it builds gets
                (the first start's, and each ``switch_backend``'s); None is
                ``SubAgentPolicy()``.

        Raises:
            TypeError: ``subagents`` is neither a ``SubAgentPolicy`` nor None.
        """
        self._subagents = as_policy(subagents)
        self._settings = settings
        self._agent_configs = agent_configs
        self._app_name = settings.app_name
        # The backend it runs: None until the first start takes the settings'
        # orchestrator, or switch_backend chooses one (``backend``). The
        # session store every manager of the run is built for: None until the
        # first start takes the settings' (``store``).
        self._backend: str | None = None
        self._store: str | None = None

        # Closure captures agent_configs for lazy creation (used by _background_init)
        def _create_workflow() -> "BaseWorkflowManager":
            return create_workflow_manager_from_settings(
                agent_configs=agent_configs,
                settings=settings,
                app_name=self._app_name,
                orchestrator=self.backend,
                session_store=self.store,
                subagents=self._subagents,
            )

        self._create_fn = _create_workflow

        # Thread pool for background initialization (per-controller, single worker)
        self._init_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="workflow-init"
        )

        # Workflow state
        self._workflow: "BaseWorkflowManager | None" = None
        self._init_task: asyncio.Task[None] | None = None
        self._init_error: Exception | None = None
        self._closed = False
        # Serializes every lifecycle transition (start_background_init,
        # reinitialize/swap, close). Each of them read-modify-writes
        # ``_workflow`` across awaits, so two in flight could publish two
        # managers — leaking one — or publish after close(). The background
        # init *task* never takes this lock (close() awaits that task while
        # holding it), it checks ``_closed`` before publishing instead.
        self._lifecycle_lock = asyncio.Lock()
        # A manager currently being constructed in the init executor, and every
        # in-flight cleanup of one the controller ended up owning — whether it
        # finished building after we stopped waiting, or its release outlived
        # the cancelled caller that asked for it. Both exist because neither a
        # worker thread nor an unreachable manager's cleanup can be abandoned.
        self._construction: "_Construction | None" = None
        self._orphan_cleanups: set[asyncio.Task] = set()
        # A manager a failed reinitialization kept, still holding the run's
        # services, left behind by a switch to another backend while the
        # workflow was down: the next build borrows its services, has them
        # given over, then releases it (``switch_backend``).
        self._lender: "BaseWorkflowManager | None" = None
        # Single-flight shutdown, owned by the controller so a cancelled caller
        # cannot abandon it half-done (see close()).
        self._close_task: asyncio.Task[None] | None = None
        self.usage_tracker: "UsageTracker | None" = None
        # Status-bar jobs segment, published by JobMonitor; None when idle.
        self.jobs_status_segment: str | None = None
        # Status-bar agents segment (the open conversation's background
        # sub-agents at work: ``cli/agents_segment.py``), published by
        # JobMonitor; None when none works.
        self.agents_status_segment: str | None = None
        # Told as each published manager's background runs end
        # (``on_background_end``); None: no one.
        self._background_end: "Callable[[SessionRef | None, RunRef], None] | None" = None
        # How each published manager's background runs ask the user
        # (``set_background_input``): (ask, ready); None: they ask no one.
        self._background_input: "_Approver | None" = None
        # While a sub-agent's view is open, what the bar says of its instance,
        # in place of the main agent's model and tokens; None in the main
        # conversation.
        self.view_segment: "Callable[[], str] | None" = None

    def on_background_end(
        self, callback: "Callable[[SessionRef | None, RunRef], None] | None"
    ) -> None:
        """Tell ``callback`` as each background run of the workflow ends: the
        manager published now and every one published later (a start, a
        revive, a backend switch) is given it (its ``on_background_end``).
        None: no one."""
        self._background_end = callback
        if self._workflow is not None:
            self._watch(self._workflow)

    def set_background_input(
        self,
        ask: "Callable[[UserInputRequest], Awaitable[str]]",
        *,
        ready: "Callable[[UserInputRequest], Awaitable[None]]",
    ) -> None:
        """Ask the user the background runs' questions and permission prompts
        through ``ask``, each once ``ready`` returns: the manager published
        now and every one published later is given them (its
        ``set_background_input``)."""
        self._background_input = (ask, ready)
        if self._workflow is not None:
            self._watch(self._workflow)

    def _watch(self, manager: "BaseWorkflowManager") -> None:
        """Give ``manager``, as it is published, the background-end callback
        and the background approver (an application's own manager without
        ``on_background_end`` or ``set_background_input`` gets none)."""
        install = getattr(manager, "on_background_end", None)
        if self._background_end is not None and callable(install):
            install(self._background_end)
        approve = getattr(manager, "set_background_input", None)
        if self._background_input is not None and callable(approve):
            ask, ready = self._background_input
            approve(ask, ready=ready)

    @property
    def agent_configs(self) -> tuple["AgentConfig", ...]:
        """The agents the workflow is built from: the ``/settings`` pickers
        offer their models before it is ready."""
        return tuple(self._agent_configs)

    @property
    def backend(self) -> str:
        """The backend it runs, or the one its next start builds: an
        orchestrator's value (``adk``, ``deepagents``, ``langgraph``).

        The settings' ``orchestrator`` until the first start takes it, then
        the one ``switch_backend`` chose: the backend of the conversation the
        app is in. ``settings.orchestrator`` names the backend of new
        conversations, so a later change of it moves nothing here, and a
        model switch (``reinitialize``) never changes it. A manager handed
        to it without a start (``_workflow``) runs its own.
        """
        if self._backend is not None:
            return self._backend
        running = getattr(self._workflow, "backend_type", None)
        if running in _ORCHESTRATORS:
            return running
        return orchestrator_of(self._settings).value

    @property
    def store(self) -> str:
        """The session store every manager of the run is built for: the
        settings' ``session_store`` as the first start takes it.

        Fixed for the run: a later change of the setting takes effect at the
        next app start, so a retry after a failed start, a revive and a new
        conversation on another backend keep the store the conversations of
        this run are in. A manager handed to it without a start keeps its own.
        """
        if self._store is not None:
            return self._store
        running = getattr(self._workflow, "session_store", None)
        if isinstance(running, str):
            return running
        return self._settings.session_store

    @property
    def workflow(self) -> "BaseWorkflowManager":
        """Get the workflow manager.

        Only ever a ``READY`` one. A manager can be published but unusable —
        a failed in-place reinitialization leaves it uninitialized, and it is
        deliberately retained so a retry can reuse its (possibly in-memory)
        session store — and handing that out would look like success.

        Raises:
            RuntimeError: If no fully initialized workflow is available.
        """
        if self._workflow is None or self.state is not WorkflowState.READY:
            raise RuntimeError("Workflow not initialized yet")
        return self._workflow

    @property
    def state(self) -> WorkflowState:
        """Current lifecycle state (derived, never stored — cannot drift)."""
        if self._closed:
            return WorkflowState.CLOSED
        if self._workflow is not None:
            # A published manager that failed an in-place reinitialization is
            # no longer usable, whatever the controller last recorded.
            if getattr(self._workflow, "is_initialized", True):
                return WorkflowState.READY
            return WorkflowState.FAILED
        if self._init_task is not None and not self._init_task.done():
            return WorkflowState.INITIALIZING
        if self._init_error is not None:
            return WorkflowState.FAILED
        return WorkflowState.UNINITIALIZED

    @property
    def is_ready(self) -> bool:
        """True only when a fully initialized manager is published."""
        return self.state is WorkflowState.READY

    @property
    def next_start_builds(self) -> bool:
        """Whether the next start builds a new manager, from the settings as
        they are then: none is kept (none was built yet, or the one that
        failed to start was released). A manager a failed reinitialization
        left is kept instead, and the next start revives it, on the backend
        and the session store it had. False while one runs; True while a
        revive is in progress too (the manager is taken out to be revived),
        which is why a caller waits for a start in progress first."""
        return self._workflow is None

    @property
    def init_error(self) -> Exception | None:
        """Get initialization error, if any."""
        return self._init_error

    @property
    def model(self) -> str | None:
        """The workflow's default model (``provider:model``), or None before one exists."""
        if self._workflow is None:
            return None
        return self._workflow.model

    async def start_background_init(self) -> None:
        """Start background initialization of the workflow manager.

        Creates an async task that:
        1. Creates workflow manager in ThreadPoolExecutor
        2. Calls initialize_services() to preload LLM, build graph, etc.

        Non-blocking, single-flight and retryable:

        - already ``READY`` → no-op;
        - already ``INITIALIZING`` → no-op (the in-flight attempt is joined by
          ``ensure_initialized()``), so two callers can never build two managers;
        - ``FAILED`` → the recorded error is cleared and a fresh attempt starts.

        A manager that is published but uninitialized (a failed in-place
        reinitialization) is *revived* rather than replaced: it still owns the
        session service that reinitialization preserved, and with
        ``session_store='memory'`` building a replacement would silently throw
        the conversation away. Only if reviving it fails is it released.

        Raises:
            RuntimeError: If the controller has been closed.
        """
        async with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("WorkflowController is closed")
            if self.state is WorkflowState.READY:
                return
            if self._init_task is not None and not self._init_task.done():
                return
            # The first start takes the settings' backend and store: the
            # store for the whole run.
            self._backend, self._store = self.backend, self.store
            revive, self._workflow = self._workflow, None
            self._init_error = None
            self._init_task = asyncio.create_task(self._background_init(revive))

    async def _background_init(
        self, revive: "BaseWorkflowManager | None" = None
    ) -> None:
        """Initialize workflow manager in background.

        Creates the workflow manager and calls initialize_services() to
        preload LLM, build graph, and set up checkpointing. This avoids
        lag on the first user message.

        The manager is published to ``self._workflow`` only after
        initialize_services() succeeds, so ``is_ready`` / ``ensure_initialized()``
        never report a partially-initialized or failed manager as ready — and
        only if the controller has not been closed in the meantime, so shutdown
        never leaves a live backend behind. A manager that fails (or is
        cancelled) mid-init is cleaned up rather than leaked.

        Args:
            revive: An existing, uninitialized manager to re-initialize instead
                of building a new one (see ``start_background_init``).
        """
        loop = asyncio.get_running_loop()

        def _create_workflow() -> "BaseWorkflowManager":
            return self._create_fn()

        manager: "BaseWorkflowManager | None" = revive
        lender = self._lender if revive is None else None
        lend = getattr(lender, "lend_services", None)
        loan = lend() if callable(lend) else None
        try:
            logger.debug("background_init_starting", reviving=revive is not None)

            # Step 1: Create workflow manager (sync, in thread pool)
            if manager is None:
                manager = await self._construct_manager(loop, _create_workflow)

            # Step 2: Initialize services (async - builds graph, loads LLM,
            # etc.), on the services a kept manager lends (switch_backend).
            if loan is None:
                await manager.initialize_services()
            else:
                await manager.initialize_services(services=loan)

            if self._closed:
                # close() ran while we were initializing; it has already taken
                # its snapshot of _workflow, so publishing now would strand
                # this manager. Release it instead.
                await self._cleanup_manager(manager)
                logger.debug("background_init_discarded_after_close")
                return

            if loan is not None:
                await lender.give_services(loan)
            self._workflow = manager  # at once after the give
            self._watch(manager)
            if lender is not None and self._lender is lender:
                self._lender = None
                self._spawn_cleanup(lender)
            # A recorded failure must not outlive its recovery: state,
            # ensure_initialized() and the status bar all read this field.
            self._init_error = None
            logger.info("background_init_complete", model=manager.model)

        except asyncio.CancelledError:
            if manager is not None:
                await self._cleanup_manager(manager)
            raise
        except Exception as e:
            self._init_error = e
            if manager is not None:
                await self._cleanup_manager(manager)
            logger.debug("background_init_failed", error=str(e))

    async def _construct_manager(self, loop, create_fn) -> "BaseWorkflowManager":
        """Build a manager in the init executor, keeping ownership of the result.

        The await is **shielded**: cancelling it would cancel the asyncio future
        too, and asyncio then discards whatever the (uncancellable) worker
        thread returns — a fully constructed manager, unreachable and never
        cleaned up. Shielded, the future survives, so shutdown can settle it or
        its done-callback can release it.
        """
        construction = _Construction(loop.run_in_executor(self._init_executor, create_fn))
        self._construction = construction
        try:
            manager = await asyncio.shield(construction.future)
        except BaseException:
            self._abandon_construction(construction)
            raise
        construction.claim()  # the result is ours; nobody else may release it
        if self._construction is construction:
            self._construction = None
        return manager

    def _spawn_cleanup(self, manager: "BaseWorkflowManager") -> "asyncio.Task | None":
        """Release a manager in a task the **controller** owns.

        Cleanup is not the caller's to abandon. By the time it starts, the
        manager is already unreachable — nothing else holds a reference — so a
        cleanup cancelled halfway leaks its backend (session service, sandbox,
        job manager) for the life of the process, with no one left to retry.
        Running it in a tracked task means a cancelled caller only stops
        *waiting*, and a later ``close()`` can join what it left running.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - loop already gone
            logger.warning("orphan_manager_not_cleaned")
            return None
        task = loop.create_task(self._cleanup_manager(manager))
        self._orphan_cleanups.add(task)
        task.add_done_callback(self._orphan_cleanups.discard)
        return task

    def _abandon_construction(self, construction: "_Construction") -> None:
        """Arrange for a manager we no longer want to be released, once.

        Shutdown settles ``_construction`` deterministically; this callback is
        the fallback for a cancellation that is never followed by ``close()``.
        Whichever runs first claims the result, so it is cleaned exactly once
        and never published.
        """

        def _on_done(future: "asyncio.Future") -> None:
            if not construction.claim():
                return  # shutdown got there first
            if future.cancelled() or future.exception() is not None:
                return
            self._spawn_cleanup(future.result())

        construction.future.add_done_callback(_on_done)

    async def _settle_construction(self) -> None:
        """Release anything the init executor is still building.

        Cancellation-safe *through completion*: ``cancel_init()`` is public and
        may be awaited directly, so a caller can be cancelled at either of the
        two waits here.

        - Still waiting on the worker thread: the claim is **handed back** and
          the fallback callback re-armed, so the manager is released exactly
          once by whichever of that callback or a later ``close()`` gets there
          first.
        - Already releasing the manager: the cleanup belongs to the controller
          and keeps running; it stays tracked in ``_orphan_cleanups``, which is
          what a later ``close()`` joins. Cancelling here once consumed the
          claim *and* aborted the cleanup, leaving a half-released manager that
          nothing could finish.
        """
        construction, self._construction = self._construction, None
        if construction is not None and construction.claim():
            try:
                manager = await asyncio.shield(construction.future)
            except asyncio.CancelledError:
                construction.release()
                self._construction = construction
                self._abandon_construction(construction)
                raise
            except Exception as exc:  # noqa: BLE001 - shutdown must not fail
                logger.debug("construction_failed_during_shutdown", error=str(exc))
            else:
                cleanup = self._spawn_cleanup(manager)
                if cleanup is not None:
                    await asyncio.shield(cleanup)
        await self._join_releases()

    async def _join_releases(self) -> None:
        """Wait for every release the controller owns (``_spawn_cleanup``).

        Shielded: these are the controller's tasks, and gather() would
        otherwise cancel them along with its awaiter.
        """
        if self._orphan_cleanups:
            await asyncio.shield(
                asyncio.gather(*list(self._orphan_cleanups), return_exceptions=True)
            )

    async def ensure_initialized(
        self,
        ui: "ThinkingPromptSession | None" = None,
    ) -> bool:
        """Wait for background initialization to complete.

        Reports readiness truthfully: it awaits the in-flight attempt (if any)
        and then answers from the resulting state, so a failed initialization
        is never reported as ready.

        Recovers from ``FAILED``: a fresh attempt is started (settings may have
        been corrected since), so a failed reinitialization does not wedge the
        session until restart.

        Args:
            ui: Optional UI session for showing "waiting" feedback

        Returns:
            True if a fully initialized manager is available, False otherwise
        """
        if self._closed:
            return False

        if self.state is WorkflowState.FAILED:
            await self.start_background_init()

        if self._init_task is not None and not self._init_task.done():
            # Show user we're waiting for initialization
            if ui is not None:
                ctx = ui.start_thinking(lambda: "Waiting for initialization...", content_format="ansi")
            try:
                await asyncio.shield(self._init_task)
            except asyncio.CancelledError:
                if self._init_task.cancelled():
                    return False
                raise
            finally:
                if ui is not None:
                    # Out of the transcript, on every path: a Ctrl+C that
                    # stops the waiting request ends the box with it, before
                    # the session could end it into the transcript.
                    ctx.finish(add_to_history=False, echo_to_console=False)

        # Readiness is the state, not the presence of a past error — the two
        # agreed only as long as every success remembered to clear the error.
        ready = self.state is WorkflowState.READY
        if not ready and self._init_error is not None and ui is not None:
            ui.add_error(f"Initialization failed: {self._init_error}")
        return ready

    async def reinitialize(self, model: str | None = None) -> None:
        """Reinitialize the workflow in place, with an optional new model.

        The backend stays the one it runs (``backend``), whatever
        ``settings.orchestrator`` says: a conversation never changes backend,
        and the backend is model-agnostic (ADK runs Claude natively through
        ``AnthropicLlm``). Another backend is a new conversation's
        (``switch_backend``).

        On success the manager is published fully initialized; on failure
        the controller enters ``FAILED`` with ``init_error`` set, so nothing
        can observe a READY controller wrapping an uninitialized manager
        (``workflow`` refuses to hand it out). Recovery is a fresh
        ``start_background_init()`` (``ensure_initialized()`` triggers one),
        which revives that same manager so its preserved sessions survive.

        Serialized against every other lifecycle transition.

        Args:
            model: Optional new model to use

        Raises:
            RuntimeError: If workflow is not initialized
            Exception: If reinitialization fails
        """
        async with self._lifecycle_lock:
            if self._workflow is None:
                raise RuntimeError("Cannot reinitialize - workflow not initialized")
            # A release a cancelled switch left running ends first: a switch
            # back would otherwise start a manager beside the one going.
            await self._join_releases()
            await self._reinitialize_in_place(model)

    async def switch_backend(self, backend: str) -> None:
        """Run ``backend`` from now on: the backend of the conversation the
        app opens next.

        A conversation never changes backend (each keeps its history in its
        own backend's store), so this is how an app starts one on another
        backend (the CLI's ``/new <backend>``) or opens one another backend
        keeps (``/resume``, ``--continue``, ``--resume``); nothing else
        changes it.

        While a manager runs on another backend, one for ``backend`` is
        built and started first, on the running one's services: the session
        grants, jobs, sandbox kernels, knowledge bases, embedding model and
        memory store belong to the run, so the new manager borrows them
        (``initialize_services(services=lend_services())``), the running one
        gives them over (``give_services``), the new one is published at
        once, and the old one is released, closing none of them. A failure
        before the give leaves the old one running with its services, and a
        cancel then releases the new one; a cancel once the new one is
        published stops only the wait (the release runs on, and ``close()``
        joins it). A manager that lends nothing (an application's own) has
        the new one build its own. While none runs, the next start builds
        ``backend``; a manager a failed reinitialization kept (of the backend
        before, still holding the run's services) lends them to that build,
        gives them over, and is released then (or by ``close()``, when no
        build takes them; a build that fails leaves them with it for the
        retry). A start in progress is waited for first. For the backend it
        runs already, nothing happens.

        Args:
            backend: An orchestrator's value: ``adk``, ``deepagents`` or
                ``langgraph``.

        Raises:
            ValueError: ``backend`` is no orchestrator.
            RuntimeError: The controller is closed.
            Exception: What building or starting the new manager raises
                (``ImportError`` when its extra is not installed), or what
                the give raises.
        """
        target = OrchestratorType(backend).value
        if self._init_task is not None and not self._init_task.done():
            await asyncio.shield(self._init_task)
        async with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("WorkflowController is closed")
            await self._join_releases()
            if target == self.backend:
                return
            if self.state is WorkflowState.READY:
                await self._swap_orchestrator(target)
                return
            kept, self._workflow = self._workflow, None
            if kept is not None:
                if callable(getattr(kept, "lend_services", None)) and self._lender is None:
                    self._lender = kept  # the next build borrows its services
                else:
                    self._spawn_cleanup(kept)
            self._backend = target

    async def _swap_orchestrator(self, backend: str) -> None:
        """Replace the manager with one of ``backend`` (``switch_backend``).

        Initializes the replacement fully, on the running manager's services
        (lent), before anything changes: a failed or cancelled start leaves
        the working manager in place with its services, and the replacement
        is released, closing none of them. Then the running manager gives
        its services over, and the replacement is published at once (no
        await between the two: nothing sees the old manager without its
        services), then the old one is released. The caller holds
        ``_lifecycle_lock``.

        Once the replacement is published the swap is made: a cancel while
        the old manager is released stops only the wait, and the cleanup,
        the controller's (``_spawn_cleanup``), runs on, joined by ``close()``.
        """
        old_workflow = self._workflow
        logger.info(
            "orchestrator_swap", old_backend=self.backend, new_backend=backend,
            model=old_workflow.model,
        )
        new_workflow = create_workflow_manager_from_settings(
            agent_configs=self._agent_configs,
            settings=self._settings,
            app_name=self._app_name,
            orchestrator=backend,
            session_store=self.store,
            subagents=self._subagents,
        )
        lend = getattr(old_workflow, "lend_services", None)
        loan = lend() if callable(lend) else None
        try:
            if loan is None:  # an application's own manager: none to lend
                await new_workflow.initialize_services()
            else:
                await new_workflow.initialize_services(services=loan)
        except asyncio.CancelledError:
            self._spawn_cleanup(new_workflow)  # closes nothing it borrowed
            raise
        except Exception:
            await self._cleanup_manager(new_workflow)
            raise
        if self._closed:
            await self._cleanup_manager(new_workflow)
            raise RuntimeError("WorkflowController is closed")
        if loan is not None:
            # Not given on a failure or a cancel (the give waits up to
            # BACKGROUND_RELEASE_WAIT under its locks for the old manager's
            # background runs to end, then moves all at once): the old manager
            # keeps them, and runs on, but a cancel there leaves its
            # background runs ending ``interrupted`` (the interrupt finishes
            # in its own task).
            try:
                await old_workflow.give_services(loan)
            except asyncio.CancelledError:
                self._spawn_cleanup(new_workflow)
                raise
            except Exception:
                await self._cleanup_manager(new_workflow)
                raise
            if self._closed:
                # close() came while the give waited: nothing publishes from
                # then on. The new manager owns the services now and closes
                # them; close() releases the old one, which holds none.
                await self._cleanup_manager(new_workflow)
                raise RuntimeError("WorkflowController is closed")
        self._workflow = new_workflow  # at once: no await since the give
        self._watch(new_workflow)
        self._backend = backend
        self._init_error = None
        cleanup = self._spawn_cleanup(old_workflow)
        if cleanup is not None:
            await asyncio.shield(cleanup)

    async def _reinitialize_in_place(self, model: str | None) -> None:
        """Reinitialize the live manager. The caller holds ``_lifecycle_lock``.

        On failure the manager is **kept**, not released: it rolled itself back
        to uninitialized (so ``state`` is FAILED and ``workflow`` refuses to
        hand it out), but it still owns the session service its own
        ``reinitialize(preserve_sessions=True)`` restored. Releasing it here
        closed that service — with ``session_store='memory'`` the conversation
        went with it, for a failure the user could correct and retry.
        """
        try:
            await self._workflow.reinitialize(model=model, preserve_sessions=True)
        except Exception as e:
            self._init_error = e
            logger.warning("reinitialize_failed", error=str(e))
            raise
        # Success: drop any error recorded by an earlier attempt, so state,
        # ensure_initialized() and the status bar cannot disagree.
        self._init_error = None

    async def cancel_init(self) -> None:
        """Cancel pending initialization task and shut the init executor down.

        Terminal for the executor: after this, ``start_background_init()`` can
        no longer schedule work, so use it as part of shutdown (see ``close()``)
        rather than to abort one attempt.

        Waits for any manager still under construction in the executor and
        releases it — the worker thread is not cancellable, and a manager it
        returns after we stop waiting would otherwise be unreachable.
        """
        if self._init_task and not self._init_task.done():
            self._init_task.cancel()
            try:
                await self._init_task
            except asyncio.CancelledError:
                pass
        await self._settle_construction()
        self._init_executor.shutdown(wait=False)

    @staticmethod
    async def _cleanup_manager(manager: "BaseWorkflowManager") -> None:
        """Best-effort manager cleanup; a failing cleanup is logged, not raised."""
        try:
            await manager.cleanup()
        except Exception as e:
            logger.warning("workflow_manager_cleanup_failed", error=str(e))

    async def close(self) -> None:
        """Release the controller: cancel pending init, clean up the manager.

        Idempotent and terminal — repeated calls join the same shutdown and the
        controller stays ``CLOSED``. Invoked from application shutdown (the
        ``background_init()`` context manager exit).

        The teardown runs in a task the **controller** owns, and callers join it
        under a shield: whoever asked for the shutdown may be cancelled (Ctrl+C
        during exit, a cancelled task group) without abandoning a manager
        half-cleaned or a construction still running in the executor. A later
        ``close()`` therefore waits for that work rather than returning because
        the flag is already set.
        """
        # Set synchronously, before any await: nothing may publish from here on.
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_once())
        await asyncio.shield(self._close_task)

    async def _close_once(self) -> None:
        """The actual teardown. Runs exactly once; owned by the controller.

        Takes the lifecycle lock, so it waits for an in-flight reinitialization
        or swap instead of racing it, and nothing can publish afterwards: a
        background init that finishes later sees ``_closed`` and releases its
        manager rather than installing it.
        """
        async with self._lifecycle_lock:
            await self.cancel_init()
            manager, self._workflow = self._workflow, None
            if manager is not None:
                await self._cleanup_manager(manager)
            lender, self._lender = self._lender, None
            if lender is not None:  # no build took its services
                await self._cleanup_manager(lender)

    def update_status_bar(self, ui: "ThinkingPromptSession") -> None:
        """Update UI status bar with current workflow status.

        It names the model of the main agent, whose context the ``ctx``
        segment shows (``_main_model``), then the jobs segment and the agents
        segment (``agents_status_segment``). In a sub-agent's view it names
        the instance instead (``view_segment``: its status, its own ``ctx``
        and tokens), the jobs and agents segments kept.

        Args:
            ui: UI session to update
        """
        if self._init_error:
            ui.set_status("Init failed - check API keys")
        elif self._workflow is not None and self.view_segment is not None:
            parts = [self.view_segment()]
            if self.jobs_status_segment:
                parts.append(self.jobs_status_segment)
            if self.agents_status_segment:
                parts.append(self.agents_status_segment)
            parts.extend(["Ctrl+C: cancel", "/back: main"])
            ui.set_status(" | ".join(parts))
        elif self._workflow is not None:
            parts = [_main_model(self._workflow)]
            if self.usage_tracker:
                token_summary = self.usage_tracker.format_status_bar()
                if token_summary:
                    parts.append(token_summary)
            if self.jobs_status_segment:
                parts.append(self.jobs_status_segment)
            if self.agents_status_segment:
                parts.append(self.agents_status_segment)
            parts.extend(["Ctrl+C: cancel", "/help: commands"])
            ui.set_status(" | ".join(parts))
        # If still initializing, leave status bar unchanged

    @asynccontextmanager
    async def background_init(
        self,
        ui: "ThinkingPromptSession",
    ) -> AsyncIterator[None]:
        """Context manager for background initialization lifecycle.

        Starts background init on entry, cancels on exit.
        Spawns a task to update status bar when init completes.

        Args:
            ui: UI session for status bar updates

        Usage:
            async with controller.background_init(session):
                await session.run_async()
        """
        # Start background initialization (non-blocking)
        await self.start_background_init()

        # Spawn task to update status bar when init completes
        async def wait_and_update() -> None:
            await self.ensure_initialized()
            self.update_status_bar(ui)

        update_task = asyncio.create_task(wait_and_update())

        try:
            yield
        finally:
            # Cancel the status-update task first so it isn't woken by the
            # init cancellation below, then release everything we own.
            if not update_task.done():
                update_task.cancel()
                try:
                    await update_task
                except asyncio.CancelledError:
                    pass
            await self.close()
