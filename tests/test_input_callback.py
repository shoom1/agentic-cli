"""Tests for input callback public API on BaseWorkflowManager.

The callback is held in a per-manager ContextVar rather than a plain attribute
(see ``set_input_callback``), so these assert the observable behaviour —
whether ``request_user_input`` reaches the callback — rather than the storage.
"""

import asyncio
from contextvars import Context, ContextVar
from unittest.mock import AsyncMock, patch

import pytest

from agentic_cli.workflow.events import UserInputRequest, UserInputUnavailable
from agentic_cli.workflow.sessions import close_turn_scope, open_turn_scope


def _manager():
    from agentic_cli.workflow.base_manager import BaseWorkflowManager

    with patch.object(BaseWorkflowManager, "__abstractmethods__", set()):
        manager = BaseWorkflowManager.__new__(BaseWorkflowManager)
    manager._user_input_callback = ContextVar("test_input_callback", default=None)
    return manager


def _request() -> UserInputRequest:
    return UserInputRequest(request_id="r", tool_name="t", prompt="p")


class TestInputCallbackAPI:
    async def test_set_input_callback(self):
        manager = _manager()
        callback = AsyncMock(return_value="answer")

        manager.set_input_callback(callback)

        assert await manager.request_user_input(_request()) == "answer"
        callback.assert_awaited_once()

    async def test_clear_input_callback(self):
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="answer"))

        manager.clear_input_callback()

        with pytest.raises(RuntimeError, match="No user input callback"):
            await manager.request_user_input(_request())

    async def test_clear_with_token_restores_the_previous_callback(self):
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="outer"))
        token = manager.set_input_callback(AsyncMock(return_value="inner"))

        assert await manager.request_user_input(_request()) == "inner"

        manager.clear_input_callback(token)
        assert await manager.request_user_input(_request()) == "outer"

    async def test_no_callback_raises(self):
        manager = _manager()
        with pytest.raises(RuntimeError, match="No user input callback"):
            await manager.request_user_input(_request())


class TestOnlyInsideItsTurn:
    """A task a turn started copies the turn's context, the callback with it;
    once the turn has ended, the callback does not answer it: no dialog
    opens outside a turn."""

    async def test_a_task_that_outlives_its_turn_cannot_ask(self):
        manager = _manager()
        callback = AsyncMock(return_value="answer")
        manager.set_input_callback(callback)
        go = asyncio.Event()

        async def later() -> str:
            await go.wait()
            return await manager.request_user_input(_request())

        span = open_turn_scope()
        task = asyncio.create_task(later())  # copies the turn's context
        close_turn_scope(span)  # the turn ends; the task goes on
        go.set()

        with pytest.raises(UserInputUnavailable, match="has ended"):
            await task
        callback.assert_not_awaited()

    async def test_a_task_of_a_turn_still_running_asks(self):
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="answer"))

        span = open_turn_scope()
        try:
            assert await asyncio.create_task(manager.request_user_input(_request())) == "answer"
        finally:
            close_turn_scope(span)

    async def test_a_callback_installed_outside_any_turn_answers_every_turn(self):
        """A script's (and the contract suite's ``answer_with``) pattern: one
        callback installed before any turn, asked in each turn that follows."""
        manager = _manager()
        callback = AsyncMock(return_value="answer")
        manager.set_input_callback(callback)

        for _ in range(2):
            span = open_turn_scope()
            try:
                assert await asyncio.create_task(
                    manager.request_user_input(_request())
                ) == "answer"
            finally:
                close_turn_scope(span)

        assert await manager.request_user_input(_request()) == "answer"  # and between turns
        assert callback.await_count == 3

    async def test_a_span_closed_from_another_context_ends_nothing_here(self):
        """A turn left in another context (a ``process()`` generator the GC
        finalizes while another turn runs) cannot end this turn's span."""
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="answer"))
        elsewhere = Context().run(open_turn_scope)

        span = open_turn_scope()
        try:
            with pytest.raises(ValueError):
                close_turn_scope(elsewhere)
            assert await manager.request_user_input(_request()) == "answer"
        finally:
            close_turn_scope(span)


class TestASubAgentRunWaitingOnTheUser:
    """A question or prompt of a sub-agent run that holds a working slot
    lends the slot while the user answers (the run ``input_required``), and
    takes it back after (``running``); the root's asks as before."""

    async def test_it_lends_its_slot_while_the_user_answers(self):
        from agentic_cli.workflow.agents import RUN_INPUT_REQUIRED, AgentRuns, SubAgentPolicy
        from tests.workflow.test_agent_delegate import CONVERSATION, Turn, delegations, request

        manager = _manager()
        runs = AgentRuns()
        seen: list[tuple[int, str]] = []

        async def answer(asked: UserInputRequest) -> str:
            seen.append((made.slots(CONVERSATION).free, runs.records(CONVERSATION)[0].status))
            return "B"

        async def hook(run):
            from agentic_cli.workflow.agents.delegate import RunAnswer

            return RunAnswer(text=await manager.request_user_input(_request()))

        manager.set_input_callback(answer)
        made = delegations(hook, runs=runs, policy=SubAgentPolicy(max_active=1))
        turn = Turn(lambda: made.delegate(request()))
        await asyncio.wait_for(turn.task, 5)

        assert seen == [(1, RUN_INPUT_REQUIRED)]  # its one slot free while the user answers
        assert turn.of("researcher-1") == ["started", "input_required", "running", "completed"]
        assert turn.result.result["result"] == "B"
        assert made.slots(CONVERSATION).free == 1

    async def test_the_roots_own_question_lends_nothing(self):
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="answer"))

        assert await manager.request_user_input(_request()) == "answer"


class TestTheBackgroundApprover:
    """A background run's request waits until the app says the user can be
    asked (``set_background_input``'s ``ready``: ``until_user_can_answer``);
    a turn's own never waits, nor anything without an approver."""

    async def test_only_a_background_runs_request_waits_for_its_moment(self):
        manager = _manager()
        moment = asyncio.Event()
        waited: list[str] = []

        async def ready(request: UserInputRequest) -> None:
            waited.append(request.request_id)
            await moment.wait()

        manager.set_background_input(AsyncMock(return_value="B"), ready=ready)
        await asyncio.wait_for(manager.until_user_can_answer(_request()), 1)  # outside any turn
        span = open_turn_scope()  # a turn's own
        try:
            await asyncio.wait_for(manager.until_user_can_answer(_request()), 1)
        finally:
            close_turn_scope(span)
        assert waited == []

        span = open_turn_scope(background=True)
        try:
            waiting = asyncio.create_task(manager.until_user_can_answer(_request()))
            await asyncio.sleep(0)
            assert (waiting.done(), waited) == (False, ["r"])
            moment.set()
            await asyncio.wait_for(waiting, 1)
        finally:
            close_turn_scope(span)

    async def test_without_an_approver_nothing_waits(self):
        manager = _manager()
        span = open_turn_scope(background=True)
        try:
            await asyncio.wait_for(manager.until_user_can_answer(_request()), 1)

            async def never(request: UserInputRequest) -> None:
                await asyncio.Event().wait()  # a stale ready would hold the request

            manager.set_background_input(AsyncMock(), ready=never)
            manager.clear_background_input()
            await asyncio.wait_for(manager.until_user_can_answer(_request()), 1)
        finally:
            close_turn_scope(span)

    async def test_a_background_run_can_ask_while_an_approver_is_set(self):
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="answer"))
        span = open_turn_scope(background=True)
        try:
            assert manager.can_request_user_input() is False
            with pytest.raises(UserInputUnavailable, match="background"):
                await manager.request_user_input(_request())
            manager.set_background_input(AsyncMock(), ready=AsyncMock())
            assert manager.can_request_user_input() is True
            manager.clear_background_input()
            assert manager.can_request_user_input() is False
        finally:
            close_turn_scope(span)
        assert manager.can_request_user_input() is True  # a turn's own: as before

    async def test_an_approver_set_late_is_never_waited_for_where_the_request_is_asked(self):
        """A request the app could not wait for (no approver then) is marked
        waited: an approver set while it queued behind another prompt is
        asked without awaiting its ``ready`` inside the engine's lock."""
        manager = _manager()
        manager.set_input_callback(AsyncMock(return_value="answer"))
        request = _request()
        span = open_turn_scope(background=True)
        try:
            await manager.until_user_can_answer(request)  # no approver yet

            async def never(_: UserInputRequest) -> None:
                await asyncio.Event().wait()

            manager.set_background_input(AsyncMock(), ready=never)
            answer = await asyncio.wait_for(manager.request_user_input(request), 1)
        finally:
            close_turn_scope(span)

        assert answer == "answer"
