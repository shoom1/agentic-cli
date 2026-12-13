"""One sub-agent run's control: its limits, a cancel of the run alone, and steering.

``Delegations`` (``agents/delegate.py``) makes a ``RunControl`` for each run
it starts, with the run's limits (its type's over the policy's), binds it to
the run's own task, and hands it to the backend's hook as
``AgentRun.control``; ``Delegations.control(run)`` finds a working run's.

- ``cancel(by=, error=)`` cancels the run's task: its parent's stop, the
  user's, or a limit's. The first cancel wins, and a run that has ended is
  not cancelled, nor one whose hook said its work has ended (``finish``)
  while it still reads back what the run did. A cancel that comes while
  the task goes through another waits for it: made once the task works on
  with no cancel left (the other a brief one of its own work's, a timeout
  around a call that withdraws it), never while it unwinds (the turn's).
  The hook, handling the
  ``CancelledError`` in the run's task, asks ``own_cancel`` whether it is
  the run's own: then it stops the run as a stopped turn's run stops and
  returns what it has, and the run ends ``cancelled``; any other cancel
  (the turn's: Ctrl+C) goes on.
- The time limit (``timeout``) runs while the hook does (``timing``); past
  it the run is cancelled by its limit.
- The limits checked at the run's model calls: before each, ``model_call``
  counts it and says whether it is the last allowed (``max_model_calls``),
  whose request ends with ``STEP_LIMIT_NOTE``; after each, ``used`` counts
  its tokens, and the run's total (its own calls' tokens and what its other
  calls used, ``side_tokens``: its tools' side calls, its summaries, as its
  usage record counts them) is checked: an answer past ``max_tokens`` that
  asks for tools (the run would go on) has the run cancelled by its limit
  at that answer; one that asks for none ends the run as it would, its
  result. On the call that is the run's last (``final_call``) the backend
  drops the answer's tool calls, so the run ends with that answer: no call
  past a limit is made, and nothing the model asked for runs after it. A
  model that reports no usage counts none of its own.
- ``steer(message)`` gives the run a message, which its next model call
  (``take_steering``) adds after its last message, as a user's. One that
  comes during the model call that ends the run's work has no call after
  it: as the run's stream ends with an answer, its hook asks
  ``finish_or_go_on``, and the run goes on for a message that waits
  untaken, its next model call taking it, while it may make one (not
  cancelled, at its step limit or over its token budget; a run that failed
  does not ask); else its work ends there (``finish``), in the same step.
  The result of a run that went on is each answer it ended with, in order
  (``joined_answers``). A message stays unstored until its backend says the
  run's transcript holds it (``stored``); ``Delegations`` gives the
  unstored ones (``unstored``) to the instance's next run, so a message is
  never lost.
- ``tools`` narrows the run: the backend offers the model only those (and
  ``KEPT_TOOLS``), and answers a call of any other as one of a tool the
  agent does not have; ``keeps(tool)`` says whether the run may use it.
- ``stop_cause`` is what a call the run left at its permission prompt, or
  running, is told stopped the run: its parent, its time limit or its token
  limit (None for the user's stop).

All of it runs on the event loop; nothing here blocks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from agentic_cli.workflow.agents.envelope import (
    CANCELLED_BY,
    TIME_LIMIT_ERROR,
    TOKEN_LIMIT_ERROR,
)

if TYPE_CHECKING:
    from agentic_cli.workflow.agents.policy import AgentLimits
    from agentic_cli.workflow.sessions import RunRef

#: What the run's last allowed model call is told, after its last message.
STEP_LIMIT_NOTE = (
    "You have reached the most model calls this task may make. Answer now with your best "
    "result from what you have; no tools are available for this answer."
)
#: The tools a narrowed run keeps whatever its ``tools``: its plan's (the state
#: tools, ``tools/_core/state_tools.py``) and the delegation tools
#: (``tools/_core/delegation.py``), which follow what the run may start. Named
#: here, not imported: this module imports no tool.
KEPT_TOOLS = frozenset({
    "save_plan", "get_plan", "save_tasks", "get_tasks",
    "task", "message_agent", "stop_agent", "check_agents",
})


#: What joins the answers of a run that went on (``finish_or_go_on``) in its
#: result: a blank line.
ANSWERS_JOINED_BY = "\n\n"


def joined_answers(answers: Iterable[str]) -> str:
    """A run's result text: each answer it ended with, in order, ``ANSWERS_JOINED_BY``
    between them, an empty one left out.

    A run that never went on ended with one answer, which is its result as
    it is. One that went on (a message steered during the model call that
    ended its work) ended with one more each time; none of them is lost.
    """
    return ANSWERS_JOINED_BY.join(answer for answer in answers if answer)


def configured_tool_names(tools: Iterable[Any]) -> frozenset[str]:
    """The names a type's configured tools go by, ``KEPT_TOOLS`` left out.

    A callable by its ``__name__``, a registered name as written and a dotted
    import path by its last part (what the callable it imports is called); the
    one rule for ``Delegations`` and for a manager's ``_agent_tool_names``.
    """
    names = (
        tool.strip().rsplit(".", 1)[-1] if isinstance(tool, str)
        else getattr(tool, "__name__", "")
        for tool in tools
    )
    return frozenset(name for name in names if name and name not in KEPT_TOOLS)


#: Who cancels a run at one of its limits.
LIMIT = "limit"
#: How often a cancel waiting for the run's task to get through another
#: (``RunControl._rearm``) looks again, in seconds.
REARM_EVERY = 0.05
#: What stopped a run, as a call it left at its prompt is told.
PARENT_CAUSE = "its parent"
TIME_LIMIT_CAUSE = "its time limit"
TOKEN_LIMIT_CAUSE = "its token limit"


class RunControl:
    """One sub-agent run's control (see the module docstring).

    Args:
        ref: The run.
        limits: Its limits: its type's over the policy's.
        side_tokens: What the run's other model calls have used so far (its
            tools' side calls, its summaries; not its own steps, which
            ``used`` counts), input plus output tokens, as its usage record
            counts them: counted with its own at each check. None: none.
        tools: The type's own tools this run may use, by name; None: all of
            them. ``KEPT_TOOLS`` are kept whatever it says.

    Attributes:
        ref: The run.
        limits: Its limits.
        tools: The names it narrowed the run's tools to, or None.
        cancelled: ``(by, error)`` once it is cancelled: who cancelled it
            (``parent``, ``user`` or ``limit``) and why, one line.
    """

    def __init__(
        self,
        ref: RunRef,
        limits: AgentLimits,
        *,
        side_tokens: Callable[[], int] | None = None,
        tools: frozenset[str] | None = None,
    ) -> None:
        self.ref = ref
        self.limits = limits
        self.tools = tools
        self._side_tokens = side_tokens
        self.cancelled: tuple[str, str] | None = None
        self._steering: list[str] = []
        # Messages taken by a model call whose backend has not said it stored them.
        self._taken: list[str] = []
        self._calls = 0
        self._tokens = 0
        self._final = False
        self._task: asyncio.Task[Any] | None = None
        # Whether cancel() cancelled the task, and own_cancel() has not yet
        # taken that cancel.
        self._cancelled_task = False
        # Whether the hook said the run's work has ended (finish()).
        self._finished = False
        # The model calls made when the run last went on (finish_or_go_on()).
        self._went_on_at: int | None = None

    def keeps(self, tool: str) -> bool:
        """Whether the run may use ``tool``: all of them unless narrowed, then its
        ``tools`` and ``KEPT_TOOLS``."""
        return self.tools is None or tool in self.tools or tool in KEPT_TOOLS

    # -- the run's task --------------------------------------------------------

    def bind(self, task: asyncio.Task[Any]) -> None:
        """Make ``task`` the run's: what ``cancel`` cancels.

        A cancel that came before (the run had no task yet) cancels it now.
        """
        self._task = task
        if self.cancelled is not None and not task.done():
            self._cancel_task()

    def cancel(self, *, by: str, error: str) -> None:
        """Cancel the run's task: ``by`` its parent, the user or a limit, for ``error``.

        Does nothing once the run is cancelled (the first cancel wins), its
        task has ended or its work has (``finish``). A task going through
        another cancel is cancelled once it works on with none left: after a
        timeout of its own work withdrew its cancel, the run is stopped as
        asked; one its turn unwinds (Ctrl+C) never is (one more cancel would
        cut its cleanup short), and the run ends as the turn's.

        Raises:
            ValueError: ``by`` is not ``parent``, ``user`` or ``limit``.
        """
        if by not in CANCELLED_BY:
            raise ValueError(f"A run is cancelled by its parent, user or limit, not {by!r}.")
        if (
            self.cancelled is not None
            or self._finished
            or (self._task is not None and self._task.done())
        ):
            return
        self.cancelled = (by, error)
        if self._task is not None:
            self._cancel_task()

    def finish(self) -> None:
        """In the run's task: its work has ended, so no cancel stops it from now on.

        A hook calls it as the run's stream ends (through ``finish_or_go_on``
        when the run answered), before it reads back what
        the run did (ADK reads its child session's state): a limit or a stop
        that lands during that read would otherwise end the run
        ``cancelled`` and lose an answer it has made. A cancel the run's
        work already took (``own_cancel``) stays. The turn's cancel (Ctrl+C)
        is not the control's, and still stops the read.
        """
        self._finished = True

    def finish_or_go_on(self) -> bool:
        """In the run's task, as its stream ends with an answer: finish it, or go on.

        The run goes on when a message steered to it waits untaken (it came
        during the model call that ended its work: no model call came after
        it to take it) and the run may make another model call: its work has
        not ended already (``finish``), it is not cancelled (its parent, the
        user, a limit; nor is its task going through a cancel, its turn's),
        its last allowed call has not been made (its step limit,
        ``final_call``), it is not over its token budget, and a model call
        came since it last went on (one that made none would go on for
        ever). Then the backend runs the run on, on
        its transcript, and its next model call takes the messages
        (``take_steering``), as a steer between tool calls is taken; it asks
        again as that stream ends. Otherwise the run's work has ended
        (``finish``), in this same step: a message that comes after it finds
        the run ``stopping`` (``Delegations`` waits for its end and starts a
        follow-up), and one that waits untaken here is left unstored for the
        instance's next run.

        Returns:
            True when the run goes on; False when its work has ended.
        """
        if (
            self._steering
            and not self._finished
            and self.cancelled is None
            and not (self._task is not None and self._task.cancelling())
            and not self._final
            and not self.at_step_limit
            and not self._past_token_limit()
            and self._calls != self._went_on_at
        ):
            self._went_on_at = self._calls
            return True
        self.finish()
        return False

    def own_cancel(self) -> bool:
        """In the run's task, handling a ``CancelledError``: whether it is the run's own cancel.

        True for the cancel ``cancel`` made (asked once): the task's cancel
        request is withdrawn (``uncancel``), so the hook may stop the run
        and return what it has. False for any other cancel (the turn's):
        the hook lets it go on.
        """
        if not self._cancelled_task:
            return False
        self._cancelled_task = False
        task = asyncio.current_task()
        if task is not None and task is self._task:
            task.uncancel()
        return True

    @contextmanager
    def timing(self) -> Iterator[None]:
        """Run the block under the run's time limit: past it, the run is cancelled by its limit.

        The clock starts with the block, as the run starts to work, and
        stops with it.
        """
        timeout = self.limits.timeout
        if timeout is None:
            yield
            return
        handle = asyncio.get_running_loop().call_later(timeout, self._out_of_time)
        try:
            yield
        finally:
            handle.cancel()

    def _out_of_time(self) -> None:
        self.cancel(by=LIMIT, error=TIME_LIMIT_ERROR)

    def _cancel_task(self) -> None:
        assert self._task is not None
        if self._task.cancelling():
            # It is going through another cancel: the turn's (Ctrl+C), whose
            # cleanup one more would cut short, or a brief one of its own
            # work's, after which it works on. Made once it does.
            asyncio.get_running_loop().call_soon(self._rearm)
            return
        self._cancelled_task = True
        self._task.cancel()

    def _rearm(self) -> None:
        """Make the cancel a task going through another one made way for.

        Looked at after the step in which the task took the cancel it was
        going through (a timeout withdraws its own as it exits, in that
        step), then every ``REARM_EVERY`` while it still goes through one (a
        timeout whose block awaits its cleanup first, or the turn's, which
        unwinds it to its end). Nothing once the task or the run's work has
        ended.
        """
        task = self._task
        if task is None or task.done() or self._finished:
            return
        if task.cancelling():
            asyncio.get_running_loop().call_later(REARM_EVERY, self._rearm)
            return
        self._cancel_task()

    # -- the limits at its model calls -------------------------------------------

    def model_call(self) -> bool:
        """Count a model call the run is about to make; True when it is the run's last.

        The last allowed (``max_model_calls``), or any call after one the
        token limit made the last, should a backend make one. That call's
        request ends with ``STEP_LIMIT_NOTE``, and its answer is the run's
        last (``final_call``).
        """
        self._calls += 1
        self._final = self._final or self.at_step_limit
        return self._final

    def used(self, input_tokens: int, output_tokens: int, *, calls: bool = True) -> None:
        """Count what one of the run's model calls used, as ``workflow/usage.py`` counts it.

        The run's total is its own calls' tokens and what its other calls
        used (``side_tokens``). Past ``max_tokens``, an answer that makes
        tool calls (``calls``: the run would go on past it) is the run's
        last, cancelled by its limit: ``cancelled`` is set and the call is
        the run's last (``final_call``), so it ends with that answer rather
        than losing it. An answer that makes none ends the run anyway: it is
        its result, whole, and nothing is cancelled. Its tokens are counted
        either way.
        """
        self._tokens += input_tokens + output_tokens
        if self.cancelled is not None or not calls or not self._past_token_limit():
            return
        self.cancelled = (LIMIT, TOKEN_LIMIT_ERROR)
        self._final = True

    def _past_token_limit(self) -> bool:
        """Whether the run's own tokens and ``side_tokens`` are past ``max_tokens``."""
        limit = self.limits.max_tokens
        if limit is None:
            return False
        side = self._side_tokens() if self._side_tokens is not None else 0
        return self._tokens + side > limit

    @property
    def stopping(self) -> bool:
        """Whether the run takes no more steps: it is cancelled, or its work has ended (``finish``)."""
        return self.cancelled is not None or self._finished

    @property
    def at_step_limit(self) -> bool:
        """Whether the run has made its last allowed model call."""
        limit = self.limits.max_model_calls
        return limit is not None and self._calls >= limit

    @property
    def final_call(self) -> bool:
        """Whether the model call in progress is the run's last: its answer's tool calls are dropped."""
        return self._final

    # -- steering --------------------------------------------------------------

    def steer(self, message: str) -> None:
        """Give the run ``message``, for its next model call.

        Raises:
            ValueError: ``message`` is not text, or blank.
        """
        if not isinstance(message, str) or not message.strip():
            raise ValueError("A message steered to a run is text.")
        self._steering.append(message)

    def take_steering(self) -> list[str]:
        """The messages given since the run's last model call, oldest first; given once."""
        taken, self._steering = self._steering, []
        self._taken.extend(taken)
        return taken

    def stored(self, count: int | None = None) -> None:
        """The run's transcript now holds the first ``count`` messages taken (all, for None)."""
        del self._taken[:count]

    def unstored(self) -> list[str]:
        """The messages the run's transcript does not hold: taken and not yet stored, then never taken."""
        return [*self._taken, *self._steering]

    @property
    def stop_cause(self) -> str | None:
        """What stopped the run, for a call it left at its prompt or running.

        None while it works, or for the user's stop.
        """
        if self.cancelled is None:
            return None
        by, error = self.cancelled
        if by == "parent":
            return PARENT_CAUSE
        if by == LIMIT:
            return TOKEN_LIMIT_CAUSE if error == TOKEN_LIMIT_ERROR else TIME_LIMIT_CAUSE
        return None
