"""One sub-agent run's control (``workflow/agents/control.py``), alone.

A ``RunControl`` holds a run's limits, cancels the run's own task (its
parent's stop, the user's, a limit's), counts the run's model calls and
tokens against its limits, and keeps the messages steered to it until its
next model call (and those its transcript does not hold yet, ``unstored``),
and says what stopped it (``stop_cause``). Driven here with a plain asyncio task for the run.
"""

from __future__ import annotations

import asyncio
import functools

import pytest

from agentic_cli.workflow.agents.control import (
    ANSWERS_JOINED_BY,
    KEPT_TOOLS,
    LIMIT,
    PARENT_CAUSE,
    STEP_LIMIT_NOTE,
    TIME_LIMIT_CAUSE,
    TOKEN_LIMIT_CAUSE,
    RunControl,
    configured_tool_names,
    joined_answers,
)
from agentic_cli.workflow.agents.envelope import TIME_LIMIT_ERROR, TOKEN_LIMIT_ERROR
from agentic_cli.workflow.agents.policy import AgentLimits
from agentic_cli.workflow.sessions import RunRef

REF = RunRef(
    agent="researcher", instance="researcher-1", run="researcher-1#1", parent_run=None, depth=1
)


def control(**limits) -> RunControl:
    return RunControl(REF, AgentLimits(**limits))


async def a_run(made: RunControl) -> tuple[asyncio.Task, asyncio.Event]:
    """A run's task bound to ``made``, waiting until cancelled; the event set once it waits."""
    waiting = asyncio.Event()

    async def run() -> str:
        waiting.set()
        await asyncio.Event().wait()
        return "never"  # pragma: no cover

    task = asyncio.create_task(run())
    made.bind(task)
    await waiting.wait()
    return task, waiting


def test_the_step_limit_note():
    assert STEP_LIMIT_NOTE == (
        "You have reached the most model calls this task may make. Answer now with your best "
        "result from what you have; no tools are available for this answer."
    )


def test_it_holds_its_run_and_limits():
    made = control(max_model_calls=3, timeout=2.5)
    assert (made.ref, made.limits, made.cancelled) == (
        REF, AgentLimits(max_model_calls=3, timeout=2.5), None,
    )


class TestCancel:
    async def test_cancels_the_runs_task_and_says_who_and_why(self):
        made = control()
        task, _ = await a_run(made)

        made.cancel(by="parent", error="no longer needed")

        with pytest.raises(asyncio.CancelledError):
            await task
        assert made.cancelled == ("parent", "no longer needed")

    async def test_the_first_cancel_wins(self):
        made = control()
        task, _ = await a_run(made)

        made.cancel(by="limit", error=TIME_LIMIT_ERROR)
        made.cancel(by="parent", error="no longer needed")

        with pytest.raises(asyncio.CancelledError):
            await task
        assert made.cancelled == ("limit", TIME_LIMIT_ERROR)

    async def test_a_run_that_has_ended_is_not_cancelled(self):
        made = control()

        async def run() -> str:
            return "done"

        task = asyncio.create_task(run())
        made.bind(task)
        assert await task == "done"

        made.cancel(by="parent", error="too late")

        assert made.cancelled is None

    async def test_a_run_whose_work_has_ended_is_not_cancelled(self):
        """Its hook said its work ended (``finish``) and still reads back what
        the run did: neither a stop nor its time limit cancels it then."""
        made = control(timeout=0.05)

        async def run() -> str:
            with made.timing():
                made.finish()
                made.cancel(by="parent", error="no longer needed")
                await asyncio.sleep(0.1)  # reading what it did, past its time limit
            return "its answer"

        task = asyncio.create_task(run())
        made.bind(task)

        assert await asyncio.wait_for(task, 5) == "its answer"
        assert made.cancelled is None

    async def test_a_cancel_before_the_task_is_bound_cancels_it_then(self):
        made = control()
        made.cancel(by="user", error="stopped")
        task = asyncio.create_task(asyncio.Event().wait())

        made.bind(task)

        with pytest.raises(asyncio.CancelledError):
            await task
        assert made.cancelled == ("user", "stopped")

    async def test_a_task_its_turn_is_unwinding_is_not_cancelled_again(self):
        """A limit that fires while the turn's cancel (Ctrl+C) unwinds the run
        adds no cancel of its own, which would cut the run's cleanup short,
        however long that cleanup waits: the hook sees the turn's cancel
        alone."""
        made = control()
        seen: dict = {}
        looks: list[int] = []
        rearm = made._rearm
        made._rearm = lambda: (looks.append(1), rearm())[1]

        async def run() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                seen["own"] = made.own_cancel()
                seen["cancelling"] = asyncio.current_task().cancelling()
                await asyncio.sleep(0.2)  # its cleanup, longer than a look for the limit's
                seen["cleaned up"] = True
                raise

        task = asyncio.create_task(run())
        made.bind(task)
        await asyncio.sleep(0)

        task.cancel()  # the turn's, not yet delivered
        made.cancel(by="limit", error=TIME_LIMIT_ERROR)

        with pytest.raises(asyncio.CancelledError):
            await task
        assert seen == {"own": False, "cancelling": 1, "cleaned up": True}
        # It looks again every REARM_EVERY (50 ms), not on every loop step.
        assert len(looks) <= 6

    def test_who_cancels_is_the_parent_the_user_or_a_limit(self):
        with pytest.raises(ValueError, match="parent, user or limit"):
            control().cancel(by="someone", error="why")


def limit_in_the_timeouts_tick(made: RunControl) -> None:
    """Fire ``made``'s time limit in the next tick: the one an ``asyncio.timeout(0)``
    entered just before fires in, after the timeout's own cancel."""
    asyncio.get_running_loop().call_soon(
        functools.partial(made.cancel, by=LIMIT, error=TIME_LIMIT_ERROR)
    )


class TestALimitDuringABriefCancel:
    """A cancel that comes while the run's task goes through another waits for
    it: the turn's (Ctrl+C), which unwinds the run and which it never cuts
    short (above), or a brief one of the run's own work (a timeout around a
    call, which the timeout's exit withdraws), after which the run works on
    and the cancel is made."""

    async def test_it_cancels_the_run_once_the_timeout_has_withdrawn_its_own(self):
        """The timeout fires, and the limit in the same tick, before the
        run's task has taken the timeout's cancel. Before, the limit's
        cancel was lost there, and the run worked on past its limit."""
        made = control()
        seen: dict = {}

        async def run() -> str:
            try:
                try:
                    async with asyncio.timeout(0):  # fires at the next tick
                        limit_in_the_timeouts_tick(made)
                        await asyncio.Event().wait()
                except TimeoutError:
                    seen["timed out"] = asyncio.current_task().cancelling()
                await asyncio.Event().wait()  # the run works on
            except asyncio.CancelledError:
                seen["own"] = made.own_cancel()
                if not seen["own"]:
                    raise
                return "what it had"
            return "never"  # pragma: no cover

        task = asyncio.create_task(run())
        made.bind(task)

        assert await asyncio.wait_for(task, 1) == "what it had"
        assert seen == {"timed out": 0, "own": True}
        assert made.cancelled == (LIMIT, TIME_LIMIT_ERROR)

    async def test_it_waits_for_a_timeout_that_withdraws_its_cancel_after_a_cleanup(self):
        """The timeout's block awaits its cleanup before it exits (a client it
        closes): the run's task goes through the timeout's cancel for more
        than a tick, and the limit's is made once it has."""
        made = control()

        async def run() -> str:
            try:
                try:
                    async with asyncio.timeout(0):
                        limit_in_the_timeouts_tick(made)
                        try:
                            await asyncio.Event().wait()
                        finally:
                            await asyncio.sleep(0.01)  # the cleanup
                except TimeoutError:
                    pass
                await asyncio.Event().wait()  # the run works on
            except asyncio.CancelledError:
                if not made.own_cancel():
                    raise
                return "what it had"
            return "never"  # pragma: no cover

        task = asyncio.create_task(run())
        made.bind(task)

        assert await asyncio.wait_for(task, 1) == "what it had"
        assert made.cancelled == (LIMIT, TIME_LIMIT_ERROR)

    async def test_a_run_whose_work_ends_meanwhile_is_not_cancelled(self):
        """The run's work ends (``finish``) as the timeout withdraws its
        cancel: the limit's cancel is not made then, as no cancel is after
        ``finish``, and the run reads back what it did."""
        made = control()

        async def run() -> str:
            try:
                async with asyncio.timeout(0):
                    limit_in_the_timeouts_tick(made)
                    await asyncio.Event().wait()
            except TimeoutError:
                made.finish()
            await asyncio.sleep(0.1)  # reading back what it did, past a look for the limit's
            return "its answer"

        task = asyncio.create_task(run())
        made.bind(task)

        assert await asyncio.wait_for(task, 1) == "its answer"
        assert made.cancelled == (LIMIT, TIME_LIMIT_ERROR)


class TestItsOwnCancel:
    """The hook, handling a ``CancelledError`` in the run's task, asks
    ``own_cancel`` whether it is the run's own (then it ends the run and
    returns) or its turn's (then it raises)."""

    async def test_the_controls_cancel_is_the_runs_own_and_is_withdrawn(self):
        made = control()
        seen: dict = {}

        async def run() -> str:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                seen["own"] = made.own_cancel()
                seen["cancelling"] = asyncio.current_task().cancelling()
                await asyncio.sleep(0)  # the run may still finish its work
                return "what it had"
            return "never"  # pragma: no cover

        task = asyncio.create_task(run())
        made.bind(task)
        await asyncio.sleep(0)

        made.cancel(by="parent", error="no longer needed")

        assert await task == "what it had"
        assert seen == {"own": True, "cancelling": 0}

    async def test_another_cancel_is_not(self):
        made = control()
        seen: dict = {}

        async def run() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                seen["own"] = made.own_cancel()
                raise

        task = asyncio.create_task(run())
        made.bind(task)
        await asyncio.sleep(0)

        task.cancel()  # the turn's cancel reaching the run's task

        with pytest.raises(asyncio.CancelledError):
            await task
        assert seen == {"own": False}
        assert made.cancelled is None


class TestTheTimeLimit:
    async def test_past_it_the_run_is_cancelled_by_its_limit(self):
        made = control(timeout=0.05)

        async def run() -> None:
            with made.timing():
                await asyncio.Event().wait()

        task = asyncio.create_task(run())
        made.bind(task)

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert made.cancelled == ("limit", TIME_LIMIT_ERROR)

    async def test_a_run_that_ends_in_time_is_not_cancelled_later(self):
        made = control(timeout=0.05)

        async def run() -> str:
            with made.timing():
                return "done"

        task = asyncio.create_task(run())
        made.bind(task)
        assert await task == "done"
        await asyncio.sleep(0.1)

        assert made.cancelled is None

    async def test_the_clock_starts_with_the_block(self):
        made = control(timeout=1.0)

        async def run() -> str:
            await asyncio.sleep(1.2)  # waiting before it works: not counted
            with made.timing():
                await asyncio.sleep(0.05)
            return "done"

        task = asyncio.create_task(run())
        made.bind(task)

        assert await asyncio.wait_for(task, 5) == "done"
        assert made.cancelled is None


class TestTheStepLimit:
    def test_the_last_allowed_call_is_said_so(self):
        made = control(max_model_calls=3)

        assert [made.model_call() for _ in range(3)] == [False, False, True]
        assert (made.at_step_limit, made.final_call) == (True, True)

    def test_before_it_the_run_is_not_at_its_limit(self):
        made = control(max_model_calls=3)
        made.model_call()

        assert (made.at_step_limit, made.final_call) == (False, False)

    def test_without_a_limit_no_call_is_the_last(self):
        made = control()

        assert [made.model_call() for _ in range(200)] == [False] * 200
        assert made.at_step_limit is False


class TestTheTokenLimit:
    async def test_up_to_it_nothing_happens(self):
        made = control(max_tokens=100)
        made.used(60, 20)
        made.used(15, 5)

        assert (made.cancelled, made.final_call) == (None, False)

    async def test_past_it_the_run_ends_at_that_answer_cancelled_by_its_limit(self):
        made = control(max_tokens=100)
        task, _ = await a_run(made)

        made.used(60, 20)
        made.used(30, 10)

        # Not its task: the answer that went over is the run's last.
        assert (made.cancelled, made.final_call) == (("limit", TOKEN_LIMIT_ERROR), True)
        assert not task.cancelled() and not task.done()
        task.cancel()

    def test_once_past_it_every_call_is_the_last(self):
        """The token limit makes the call in progress the run's last; a call
        after it (should a backend make one) is the last too."""
        made = control(max_tokens=100)
        made.model_call()
        made.used(90, 20)

        made.model_call()

        assert made.final_call is True

    async def test_the_runs_side_calls_count_with_its_own(self):
        """``side_tokens``: what the run's tools' side calls and its summaries
        used so far, as its usage record counts them."""
        side = {"tokens": 0}
        made = RunControl(REF, AgentLimits(max_tokens=100), side_tokens=lambda: side["tokens"])
        task, _ = await a_run(made)

        made.used(40, 10)
        assert made.cancelled is None
        side["tokens"] = 45  # a side call its tool made meanwhile
        made.used(5, 5)  # 50 + 10 of its own, 45 besides: 105

        assert (made.cancelled, made.final_call) == (("limit", TOKEN_LIMIT_ERROR), True)
        task.cancel()

    def test_without_a_limit_any_number_is_fine(self):
        made = control()
        made.used(10**9, 10**9)

        assert made.cancelled is None

    async def test_an_answer_past_it_that_makes_no_call_ends_the_run_as_it_would(self):
        made = control(max_tokens=100)
        task, _ = await a_run(made)

        made.used(60, 20)
        made.used(30, 10, calls=False)

        # It is the run's last answer anyway: its result, whole.
        assert (made.cancelled, made.final_call) == (None, False)
        # Counted all the same: an answer past it that would go on is the last.
        made.used(1, 1)
        assert (made.cancelled, made.final_call) == (("limit", TOKEN_LIMIT_ERROR), True)
        task.cancel()


class TestSteering:
    def test_messages_are_taken_oldest_first_once(self):
        made = control()
        made.steer("Also give Z.")
        made.steer("In metric units.")

        assert made.take_steering() == ["Also give Z.", "In metric units."]
        assert made.take_steering() == []

    @pytest.mark.parametrize("message", ["", "   ", None])
    def test_a_message_is_text(self, message):
        with pytest.raises(ValueError, match="text"):
            control().steer(message)

    def test_until_stored_a_taken_message_is_unstored(self):
        """A message the run's transcript does not hold yet: taken by a model
        call whose backend has not stored it, or never taken."""
        made = control()
        made.steer("Also give Z.")
        made.steer("In metric units.")
        made.take_steering()
        made.steer("And quickly.")

        assert made.unstored() == ["Also give Z.", "In metric units.", "And quickly."]
        made.stored(1)
        assert made.unstored() == ["In metric units.", "And quickly."]
        made.stored()  # every one taken
        assert made.unstored() == ["And quickly."]
        made.take_steering()
        made.stored()
        assert made.unstored() == []


class TestWhyItStopped:
    """What a call the run left at its prompt is told stopped the run
    (``stop_cause``): its parent or one of its limits; None for the user."""

    def test_nothing_while_it_runs(self):
        assert control().stop_cause is None

    @pytest.mark.parametrize("by, error, cause", [
        ("parent", "no longer needed", "its parent"),
        ("limit", TIME_LIMIT_ERROR, "its time limit"),
        ("limit", TOKEN_LIMIT_ERROR, "its token limit"),
        ("user", "stopped by the user", None),
    ])
    def test_who_cancelled_it(self, by, error, cause):
        made = control()
        made.cancel(by=by, error=error)

        assert made.stop_cause == cause

    def test_the_causes(self):
        assert (PARENT_CAUSE, TIME_LIMIT_CAUSE, TOKEN_LIMIT_CAUSE) == (
            "its parent", "its time limit", "its token limit",
        )


class TestFinishOrGoOn:
    """As the run's work ends (``finish_or_go_on``): it goes on while a message
    steered to it waits untaken and it may make another model call; else its
    work has ended (``finish``), in the same step."""

    def test_with_no_message_waiting_its_work_has_ended(self):
        made = control()
        made.model_call()

        assert made.finish_or_go_on() is False
        assert made.stopping is True

    def test_a_message_waiting_untaken_makes_it_go_on_until_none_waits(self):
        made = control()
        made.model_call()
        made.steer("Also give Z.")

        assert made.finish_or_go_on() is True
        assert made.stopping is False
        # Its next model call takes the message, and another comes meanwhile.
        assert made.take_steering() == ["Also give Z."]
        made.model_call()
        made.stored()
        made.steer("In metric units.")
        assert made.finish_or_go_on() is True
        made.take_steering()
        made.model_call()
        made.stored()

        assert made.finish_or_go_on() is False
        assert (made.stopping, made.unstored()) == (True, [])

    def test_a_message_its_last_call_took_is_no_reason(self):
        made = control()
        made.steer("Also give Z.")
        made.take_steering()
        made.model_call()

        assert made.finish_or_go_on() is False

    def test_once_its_work_has_ended_a_message_is_left_for_the_next_run(self):
        made = control()
        made.model_call()
        assert made.finish_or_go_on() is False

        made.steer("Too late.")  # Delegations refuses it once stopping; here it waits

        assert made.unstored() == ["Too late."]

    @pytest.mark.parametrize("why", ["cancelled", "step_limit", "token_budget"])
    def test_a_run_that_may_make_no_more_calls_does_not_go_on(self, why):
        """Cancelled (its parent, the user, a limit), at its step limit (its
        last allowed call answered), or over its token budget (an answer past
        it that makes no call is its result): its work ends, the message
        left unstored for the instance's next run."""
        made = control(max_model_calls=2, max_tokens=100)
        made.model_call()
        if why == "cancelled":
            made.cancel(by="parent", error="no longer needed")
        elif why == "step_limit":
            made.model_call()
        else:
            made.used(90, 20, calls=False)
        made.steer("Also give Z.")

        assert made.finish_or_go_on() is False
        assert made.stopping is True
        assert made.unstored() == ["Also give Z."]

    async def test_a_task_its_turn_is_cancelling_does_not_go_on(self):
        made = control()
        seen: dict = {}

        async def run() -> None:
            made.model_call()
            made.steer("Also give Z.")
            asyncio.current_task().cancel()  # the turn's (Ctrl+C), not yet delivered
            seen["goes on"] = made.finish_or_go_on()
            await asyncio.sleep(0)

        task = asyncio.create_task(run())
        made.bind(task)

        with pytest.raises(asyncio.CancelledError):
            await task
        assert seen == {"goes on": False}

    def test_a_run_whose_work_has_ended_never_goes_on(self):
        """A hook that finished the run (``finish``) before it asks: the run is
        stopping (no steer, no cancel reaches it), so it must not work on."""
        made = control()
        made.finish()
        made.steer("Also give Z.")

        assert made.finish_or_go_on() is False
        assert made.unstored() == ["Also give Z."]

    def test_a_step_that_made_no_model_call_does_not_go_on_again(self):
        """The backend went on and its stream ended without a model call (none
        took the message): its work ends rather than going on for ever."""
        made = control()
        made.model_call()
        made.steer("Also give Z.")
        assert made.finish_or_go_on() is True

        assert made.finish_or_go_on() is False
        assert made.unstored() == ["Also give Z."]


class TestJoinedAnswers:
    """A run that went on: its result is each answer it ended with, in order."""

    def test_a_blank_line_between_them_and_none_empty(self):
        assert ANSWERS_JOINED_BY == "\n\n"
        assert joined_answers(["Y is 7.", "", "Z is 9."]) == "Y is 7.\n\nZ is 9."

    def test_one_answer_is_itself(self):
        assert joined_answers(["Y is 7."]) == "Y is 7."
        assert joined_answers([]) == ""


class TestStopping:
    """A run that takes no more steps: cancelled, or its work has ended."""

    def test_a_working_run_is_not(self):
        assert control().stopping is False

    def test_a_cancelled_one_is(self):
        made = control()
        made.cancel(by="parent", error="enough")

        assert made.stopping is True

    def test_one_whose_work_has_ended_is(self):
        made = control()
        made.finish()

        assert made.stopping is True


class TestTheToolsItKeeps:
    """A narrowed run's tools: its own ``tools``, and those every run keeps."""

    def test_a_run_not_narrowed_keeps_every_tool(self):
        control = RunControl(REF, AgentLimits())

        assert control.tools is None
        assert control.keeps("lookup") and control.keeps("anything")

    def test_a_narrowed_run_keeps_its_tools_its_plan_and_its_delegation_tools(self):
        control = RunControl(REF, AgentLimits(), tools=frozenset({"lookup"}))

        names = ["lookup", "fetch_page", "save_plan", "get_tasks", "task",
                 "check_agents"]
        assert [name for name in names if control.keeps(name)] == [
            "lookup", "save_plan", "get_tasks", "task", "check_agents",
        ]
        assert not RunControl(REF, AgentLimits(), tools=frozenset()).keeps("lookup")

    def test_every_run_keeps_the_state_tools_and_the_delegation_tools(self):
        from agentic_cli.tools._core import state_tools
        from agentic_cli.tools._core.delegation import FOLLOW_UP_TOOLS, TASK_TOOL

        assert KEPT_TOOLS == {
            *(name for name, _ in state_tools._STATE_TOOLS), TASK_TOOL,
            *FOLLOW_UP_TOOLS,
        }


class TestConfiguredToolNames:
    """The names a type's configured tools go by: one rule for every caller."""

    def test_a_name_a_dotted_path_and_a_callable_each_by_its_own(self):
        def lookup():
            return {}

        names = configured_tool_names(
            ["web_fetch", "my_pkg.tools.custom_tool", lookup, "  padded  "]
        )

        assert names == {"web_fetch", "custom_tool", "lookup", "padded"}

    def test_the_state_and_delegation_tools_are_left_out(self):
        assert configured_tool_names(["save_plan", "task", "lookup", ""]) == {"lookup"}
