"""A background run's own events (``workflow/agents/run_events.py``).

A background run outlives the turn that started it, so it reports to a
``RunEvents`` of its own: what it reports is kept, the last
``RUN_EVENTS_KEPT`` of it, and a viewer follows the run, its history first,
then each event as it comes, until the run ends. It is the run's reporter
(``live_events.reporting``), so whatever reports through the context's
reporter reaches it, from any thread.
"""

from __future__ import annotations

import asyncio

from agentic_cli.workflow import live_events
from agentic_cli.workflow.agents.run_events import RUN_EVENTS_KEPT, RunEvents
from agentic_cli.workflow.events import WorkflowEvent
from agentic_cli.workflow.live_events import LiveEvents
from agentic_cli.workflow.sessions import RunRef, reset_active_run, set_active_run
from tests.loop_guard import no_blocking_calls

RUN = RunRef(agent="researcher", instance="researcher-1", run="researcher-1#1",
             parent_run=None, depth=1)


def note(text: str) -> WorkflowEvent:
    return WorkflowEvent.text(text)


def texts(events: list[WorkflowEvent]) -> list[str]:
    return [event.content for event in events]


async def followed(events: RunEvents) -> list[WorkflowEvent]:
    return [event async for event in events.follow()]


class TestTheHistory:
    async def test_what_is_reported_is_kept_in_order(self):
        events = RunEvents()
        for text in ("one", "two", "three"):
            events.report(note(text))
        assert texts(events.history()) == ["one", "two", "three"]

    async def test_only_the_last_are_kept(self):
        assert RUN_EVENTS_KEPT == 1000
        events = RunEvents(kept=3)
        for n in range(5):
            events.report(note(str(n)))
        assert texts(events.history()) == ["2", "3", "4"]

    async def test_it_is_a_copy(self):
        events = RunEvents()
        events.report(note("one"))
        events.history().clear()
        assert texts(events.history()) == ["one"]


class TestFollowing:
    async def test_the_history_then_each_event_until_the_run_ends(self):
        events = RunEvents()
        events.report(note("before"))
        follower = asyncio.create_task(followed(events))
        await asyncio.sleep(0)
        events.report(note("during"))
        events.close()

        assert texts(await asyncio.wait_for(follower, 5)) == ["before", "during"]
        assert events.ended is True

    async def test_after_the_end_the_history_alone(self):
        events = RunEvents()
        events.report(note("one"))
        events.close()
        assert texts(await asyncio.wait_for(followed(events), 5)) == ["one"]

    async def test_every_follower_gets_everything(self):
        events = RunEvents()
        first = asyncio.create_task(followed(events))
        second = asyncio.create_task(followed(events))
        await asyncio.sleep(0)
        events.report(note("one"))
        events.close()
        assert [texts(await asyncio.wait_for(t, 5)) for t in (first, second)] == [
            ["one"], ["one"],
        ]

    async def test_a_follower_that_stops_early_is_let_go(self):
        events = RunEvents()
        events.report(note("one"))
        stream = events.follow()
        assert (await anext(stream)).content == "one"
        await stream.aclose()
        assert not events._followers  # let go: no queue keeps filling
        events.report(note("two"))  # nobody follows: nothing waits for it
        events.close()
        assert texts(await asyncio.wait_for(followed(events), 5)) == ["one", "two"]

    async def test_it_blocks_no_event_loop(self):
        events = RunEvents()
        with no_blocking_calls():
            follower = asyncio.create_task(followed(events))
            await asyncio.sleep(0)
            events.report(note("one"))
            events.close()
            assert texts(await asyncio.wait_for(follower, 5)) == ["one"]


class TestAsTheRunsReporter:
    async def test_what_is_reported_through_the_context_reaches_it(self):
        events = RunEvents()
        token = set_active_run(RUN)
        try:
            with live_events.reporting(events):
                assert live_events.current() is events
                assert live_events.report(note("from the run")) is True
        finally:
            reset_active_run(token)
        (kept,) = events.history()
        # An event that names no run is the run's in progress, as on a turn's.
        assert (kept.content, kept.run) == ("from the run", RUN)

    async def test_from_another_thread_on_its_loop(self):
        events = RunEvents()
        await asyncio.to_thread(events.report, note("from a thread"))
        await asyncio.sleep(0)
        assert texts(events.history()) == ["from a thread"]

    async def test_it_is_a_live_events_whose_notices_are_once_per_run(self):
        events = RunEvents()
        assert isinstance(events, LiveEvents)
        assert (events.first("summary_failed"), events.first("summary_failed")) == (True, False)
