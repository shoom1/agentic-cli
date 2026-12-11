"""``/new`` and ``/resume`` while background sub-agents work.

A background run lives as long as its manager: ``/new`` and ``/resume`` on
the same backend leave it working, and its conversation stays held by this
process (``ConversationLock``) until its last background run ends, so no
other process opens it meanwhile; ``/resume`` back to it takes that hold
again, and its notice comes once it ends. On the memory store, which keeps
one conversation, ``/new`` stops the left conversation's background runs
(``interrupted``) before it drops it, and says so once.

The app is a real ``BaseCLIApp`` around the shared contract's crew
(``tests/cli/test_background_notices.py::app_on``), its session a fake.
"""

from __future__ import annotations

import asyncio
import os

from agentic_cli.cli.conversation_lock import ConversationLock, Taken
from agentic_cli.workflow.agents import RUN_INPUT_REQUIRED, RUN_INTERRUPTED
from tests.cli.test_background_input import shown_while, started_and_held
from tests.cli.test_background_notices import app_on, quiet_app, said  # noqa: F401 - fixture
from tests.loop_guard import no_blocking_calls
from tests.workflow.test_subagents_contract import (  # noqa: F401 - fixtures
    HELD,
    SESSION,
    asking_background_team,
    backend,
    calls,
    delegate,
    make_crew,
    project,
    says,
    until,
    use,
)

#: What ``/new`` on the memory store says of the background runs it stopped.
STOPPED_ONE = (
    "Stopped 1 background sub-agent of the conversation you left: "
    "the memory store keeps one conversation."
)
STOPPED_TWO = (
    "Stopped 2 background sub-agents of the conversation you left: "
    "the memory store keeps one conversation."
)
#: What the app says once of a run of the conversation it left that waits on the user.
NEEDS_YOU = f"researcher-1 of conversation {SESSION} needs you: /resume {SESSION} to answer it."


def held_elsewhere(app, session_id: str) -> int | None:
    """Whether another lock (another process's, as this test plays it) is
    refused ``session_id``'s conversation: the holder's process id, else None
    (taken and let go at once)."""
    lock = ConversationLock(app._place().locks)
    taken = lock.acquire(app._conversation_key(session_id))
    if isinstance(taken, Taken):
        lock.abandon(taken)
        return None
    return taken


class TestNewOnADurableStore:
    async def test_the_left_conversation_stays_held_until_its_run_ends(self, make_crew):
        crew, app = await started_and_held(
            make_crew, store="sqlite", researcher=[calls(use("contract_hold", "r1")), says("X.")],
        )
        assert app._hold(SESSION) is None  # held, as the start holds an id it was given

        with no_blocking_calls():
            new = await app.start_new_session(crew.backend)

        assert app._session_id == new
        assert held_elsewhere(app, SESSION) == os.getpid()  # still held, by this process
        assert crew.records()[0].status == "running"  # working on, in the background

        HELD["go"].set()
        await until(lambda: not crew.background())

        assert held_elsewhere(app, SESSION) is None
        assert said(app.session, "add_warning") == []

    async def test_resume_back_takes_its_hold_and_tells_its_notice(self, make_crew):
        crew, app = await started_and_held(
            make_crew, store="sqlite", coordinator=[says("X is 42, it says.")],
            researcher=[calls(use("contract_hold", "r1")), says("X is 42.")],
        )
        app._hold(SESSION)
        await app.start_new_session(crew.backend)

        assert await app.resume_session(SESSION) is True

        assert app._session_id == SESSION
        assert held_elsewhere(app, SESSION) == os.getpid()
        async with app._background_notices.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].told)
            await asyncio.wait_for(app._background_notices.settled(), 10)
        assert said(app.session, "add_response")[-1] == "X is 42, it says."
        assert held_elsewhere(app, SESSION) == os.getpid()  # the open one: held

    async def test_its_request_waits_until_it_is_opened_again(self, make_crew, project):
        crew, app = await started_and_held(make_crew, store="sqlite")
        shown = shown_while(app)
        app._hold(SESSION)

        async with app._background_input.running():
            await app.start_new_session(crew.backend)
            HELD["go"].set()
            await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)
            app._background_input.wake()
            assert shown == []  # not the open conversation

            assert await app.resume_session(SESSION) is True
            await until(lambda: not crew.background())

        assert shown == [False]
        assert (project / "x.txt").read_text() == "42"

    async def test_its_run_says_once_where_to_answer_it(self, make_crew, project):
        """Two requests of one run (two calls of one answer) wait: one line,
        and both are asked after ``/resume <id>``."""
        crew, app = await started_and_held(
            make_crew, store="sqlite",
            researcher=[calls(use("contract_hold", "r1")),
                        calls(use("write_file", "r2", path="x.txt", content="42"),
                              use("write_file", "r3", path="y.txt", content="7")),
                        says("Done.")],
        )
        shown = shown_while(app)
        app._hold(SESSION)

        async with app._background_input.running():
            await app.start_new_session(crew.backend)
            HELD["go"].set()
            await until(lambda: app._background_input.waiting == 2)
            app._background_input.wake()  # a tick
            await app.process_input("/help")  # a command the app took
            assert said(app.session, "add_message").count(NEEDS_YOU) == 1
            assert shown == []

            await app.process_input(f"/resume {SESSION}")
            await until(lambda: not crew.background())

        assert said(app.session, "add_message").count(NEEDS_YOU) == 1
        assert shown == [False, False]
        assert ((project / "x.txt").read_text(), (project / "y.txt").read_text()) == ("42", "7")

    async def test_a_request_that_waited_when_its_conversation_was_left_says_it(
        self, make_crew, project
    ):
        crew, app = await started_and_held(make_crew, store="sqlite")
        shown = shown_while(app)
        app._hold(SESSION)
        app.session.default_buffer.text = "half a line"

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: app._background_input.waiting == 1)  # the line holds it
            assert NEEDS_YOU not in said(app.session, "add_message")

            app.session.default_buffer.text = ""
            await app.process_input(f"/new {crew.backend}")
            assert said(app.session, "add_message").count(NEEDS_YOU) == 1

            await app.process_input(f"/resume {SESSION}")
            await until(lambda: not crew.background())

        assert said(app.session, "add_message").count(NEEDS_YOU) == 1
        assert shown == [False]

    async def test_a_run_that_asks_again_after_it_was_answered_says_it_again(
        self, make_crew, project
    ):
        """Answered after ``/resume``, left again, then asking again: a line
        for each waiting request, once each."""
        crew, app = await started_and_held(
            make_crew, store="sqlite",
            researcher=[calls(use("contract_hold", "r1")),
                        calls(use("write_file", "r2", path="x.txt", content="42")),
                        calls(use("contract_hold", "r3")),
                        calls(use("write_file", "r4", path="y.txt", content="7")),
                        says("Done.")],
        )
        shown = shown_while(app)
        app._hold(SESSION)

        def lines() -> int:
            return said(app.session, "add_message").count(NEEDS_YOU)

        async with app._background_input.running():
            await app.start_new_session(crew.backend)
            HELD["go"].set()
            await until(lambda: app._background_input.waiting == 1)  # x.txt
            assert lines() == 1
            HELD["go"].clear()  # the second hold waits again
            HELD["started"].clear()

            await app.process_input(f"/resume {SESSION}")  # x.txt asked and answered
            await asyncio.wait_for(HELD["started"].wait(), 10)
            await app.process_input(f"/new {crew.backend}")
            HELD["go"].set()
            await until(lambda: app._background_input.waiting == 1)  # y.txt
            app._background_input.wake()  # a tick
            await app.process_input("/help")  # a command the app took
            assert lines() == 2

            await app.process_input(f"/resume {SESSION}")
            await until(lambda: not crew.background())

        assert lines() == 2
        assert shown == [False, False]
        assert ((project / "x.txt").read_text(), (project / "y.txt").read_text()) == ("42", "7")


class TestNewOnTheMemoryStore:
    async def test_new_stops_the_left_conversations_background_runs(self, make_crew, monkeypatch):
        crew, app = await started_and_held(make_crew)
        at_drop: list[list[tuple[str, str]]] = []
        delete = crew.manager.delete_session

        async def delete_session(session_id, *args, **kwargs):
            at_drop.append([(r.ref.run, r.status) for r in crew.records()])
            return await delete(session_id, *args, **kwargs)

        monkeypatch.setattr(crew.manager, "delete_session", delete_session)

        with no_blocking_calls():
            new = await app.start_new_session(crew.backend)

        assert at_drop == [[("researcher-1#1", RUN_INTERRUPTED)]]  # stopped, then dropped
        assert not crew.background()
        assert said(app.session, "add_message")[-1] == (
            f"New conversation {new}. Previous: {SESSION}, not kept (session_store is memory)."
        )
        assert said(app.session, "add_warning") == [STOPPED_ONE]

    async def test_it_counts_them(self, make_crew):
        crew = make_crew(
            asking_background_team(),
            coordinator=[calls(delegate("researcher", "Find X.", "c1"),
                               delegate("researcher", "Find Y.", "c2")), says("Started two.")],
            researcher=[calls(use("contract_hold", "r1")), calls(use("contract_hold", "r2")),
                        says("[never asked]"), says("[never asked]")],
        )
        app = await app_on(crew)
        await app.process_input("Find X and Y.")
        await until(lambda: len(crew.background()) == 2)

        await app.start_new_session(crew.backend)

        assert said(app.session, "add_warning") == [STOPPED_TWO]


def two_runs_crew(make_crew, **crew_args):
    """A crew whose coordinator starts two background runs, both held."""
    return make_crew(
        asking_background_team(),
        coordinator=[calls(delegate("researcher", "Find X.", "c1"),
                           delegate("researcher", "Find Y.", "c2")), says("Started two.")],
        researcher=[calls(use("contract_hold", "r1")), calls(use("contract_hold", "r2")),
                    says("X."), says("Y.")],
        **crew_args,
    )


class TestUntilTheLastRunEnds:
    async def test_two_runs_hold_the_left_conversation_until_the_last_ends(self, make_crew):
        crew = two_runs_crew(make_crew, store="sqlite")
        app = await app_on(crew)
        app._hold(SESSION)
        await app.process_input("Find X and Y.")
        await until(lambda: len(crew.background()) == 2)
        await app.start_new_session(crew.backend)
        assert held_elsewhere(app, SESSION) == os.getpid()

        first = next(iter(crew.manager._delegations_made._background.values()))
        first.inner.cancel()  # one of them ends
        await until(lambda: len(crew.background()) == 1)
        assert held_elsewhere(app, SESSION) == os.getpid()  # the other still works

        HELD["go"].set()
        await until(lambda: not crew.background())
        assert held_elsewhere(app, SESSION) is None

    async def test_at_exit_they_stay_held_until_the_release_after_the_records(self, make_crew):
        crew = two_runs_crew(make_crew, store="sqlite")
        app = await app_on(crew)
        app._hold(SESSION)
        await app.process_input("Find X and Y.")
        await until(lambda: len(crew.background()) == 2)
        await app.start_new_session(crew.backend)

        await app._workflow_controller.close()  # the exit: its release interrupts them

        assert [r.status for r in crew.records()] == [RUN_INTERRUPTED, RUN_INTERRUPTED]
        assert held_elsewhere(app, SESSION) == os.getpid()  # not let go as the first ended
        app._let_go()  # what the exit does once everything is written
        assert held_elsewhere(app, SESSION) is None


class TestACtrlCDuringTheStop:
    async def test_the_left_conversation_is_still_dropped_and_the_stop_said_once(
        self, make_crew, monkeypatch
    ):
        crew, app = await started_and_held(make_crew)
        entered, gate = asyncio.Event(), asyncio.Event()
        real = crew.manager.interrupt_background

        async def stopping(**kwargs):
            entered.set()
            await gate.wait()
            return await real(**kwargs)

        monkeypatch.setattr(crew.manager, "interrupt_background", stopping)
        task = asyncio.create_task(app.start_new_session(crew.backend))
        await asyncio.wait_for(entered.wait(), 10)

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert SESSION in app._conversation.to_drop  # dropped at the next point
        gate.set()
        await until(lambda: not crew.background())
        await until(lambda: said(app.session, "add_warning") == [STOPPED_ONE])
        assert crew.records()[0].status == RUN_INTERRUPTED


class TestDeletingAKeptConversation:
    async def test_its_background_runs_are_interrupted_first_and_nothing_holds_it_after(
        self, make_crew
    ):
        crew, app = await started_and_held(
            make_crew, store="sqlite", researcher=[calls(use("contract_hold", "r1")), says("X.")],
        )
        app._hold(SESSION)
        await app.start_new_session(crew.backend)
        assert held_elsewhere(app, SESSION) == os.getpid()  # kept, its run working
        stopped: list[list[str]] = []
        interrupt = crew.manager.interrupt_background

        async def interrupt_background(**kwargs):
            interrupted = await interrupt(**kwargs)
            stopped.append([r.status for r in crew.records()])
            return interrupted

        crew.manager.interrupt_background = interrupt_background

        await app.process_input(f"/sessions --delete={SESSION}")

        # Stopped once, by the manager's delete, before it deleted anything.
        assert stopped == [[RUN_INTERRUPTED]]
        assert not crew.background()
        assert said(app.session, "add_success") == [f"Session '{SESSION}' deleted."]
        assert held_elsewhere(app, SESSION) is None  # not kept again after the delete
