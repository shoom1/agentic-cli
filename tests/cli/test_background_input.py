"""A background sub-agent's questions and permission prompts reach the user (``cli/background_input.py``).

The app is a real ``BaseCLIApp`` around a real manager, the shared contract's
crew (``tests/workflow/test_subagents_contract.py``: ADK on ``FakeAPI``, Deep
Agents on ``ScriptedChat``), its session a fake (``app_on``). A background
run's request waits, ``input_required``, until the user can be asked: at
once when no turn runs and the input line is empty, else when the turn
ends; at once in its instance's view; while the prompt runs only. Its dialog
is titled for the instance, and Esc (the dialog's default) denies that one
call, or gives a question an empty answer: the run goes on.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from agentic_cli.workflow.agents import RUN_COMPLETED, RUN_INPUT_REQUIRED, RUN_INTERRUPTED
from agentic_cli.workflow.events import UserInputRequest
from agentic_cli.workflow.permissions.prompt import ALLOW_ONCE_CHOICE
from tests.cli.test_background_notices import app_on, quiet_app, said  # noqa: F401 - fixture
from tests.cli.test_resume_at_startup import Session, app_with, manager  # noqa: F401 - fixtures
from tests.loop_guard import no_blocking_calls
from tests.workflow.test_subagents_contract import (  # noqa: F401 - fixtures
    HELD,
    agent,
    asking_background_team,
    backend,
    contract_block,
    contract_hold,
    calls,
    delegate,
    make_crew,
    project,
    says,
    until,
    use,
)

#: The researcher's script: it holds, then writes ``x.txt`` (a permission prompt).
WRITES_X = [calls(use("contract_hold", "r1")),
            calls(use("write_file", "r2", path="x.txt", content="42")), says("Done.")]


async def started_and_held(make_crew, *, coordinator=(), researcher=WRITES_X, **crew_args):
    """A crew whose coordinator started ``researcher-1`` in the background,
    held before it asks, and its app (the first turn typed)."""
    crew = make_crew(
        asking_background_team(),
        coordinator=[calls(delegate("researcher", "Write X.", "c1")), says("Started it."),
                     *coordinator],
        researcher=list(researcher),
        **crew_args,
    )
    app = await app_on(crew)
    await app.process_input("Write X.")
    await asyncio.wait_for(HELD["started"].wait(), 10)
    return crew, app


def shown_while(app, answer: str = ALLOW_ONCE_CHOICE) -> list[bool]:
    """Answer each permission dialog with ``answer``; the list says, per dialog,
    whether the turn lock was held as it showed."""
    shown: list[bool] = []

    async def dropdown_dialog(**kwargs):
        shown.append(app._turn_lock.locked())
        return answer

    app.session.dropdown_dialog.side_effect = dropdown_dialog
    return shown


class TestWhenItIsAsked:
    async def test_at_once_when_no_turn_runs_and_the_input_line_is_empty(
        self, make_crew, project
    ):
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)

        async with app._background_input.running():
            with no_blocking_calls():
                HELD["go"].set()
                await until(lambda: not crew.background())

        assert shown == [False]
        kwargs = app.session.dropdown_dialog.call_args.kwargs
        assert kwargs["title"] == "researcher-1 · Permission"
        assert kwargs["text"].startswith(
            "researcher-1 (researcher, run 1) wants to use `write_file`:"
        )
        assert (project / "x.txt").read_text() == "42"
        assert crew.records()[0].status == RUN_COMPLETED

    async def test_after_the_turn_that_runs_meanwhile(self, make_crew, project):
        crew, app = await started_and_held(
            make_crew, coordinator=[calls(use("contract_let_go_to_ask", "c2")), says("It asks.")],
        )
        shown = shown_while(app)

        async with app._background_input.running():
            with no_blocking_calls():
                await app.process_input("Let it go.")  # it asks while this turn runs
                await until(lambda: not crew.background())

        assert shown == [False]  # once the turn had ended
        assert said(app.session, "add_response")[-1] == "It asks."
        assert (project / "x.txt").read_text() == "42"

    async def test_text_on_the_input_line_waits_for_its_turn_to_end(self, make_crew, project):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        shown = shown_while(app)
        app.session.default_buffer.text = "half a line"

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)
            app._background_input.wake()  # a tick
            assert shown == []

            app.session.default_buffer.text = ""  # the line sent: its turn runs
            await app.process_input("half a line")
            await until(lambda: not crew.background())

        assert shown == [False]
        assert said(app.session, "add_response")[-1] == "Noted."
        assert (project / "x.txt").read_text() == "42"

    async def test_when_the_turn_lock_is_let_go(self, make_crew, project):
        """Whatever held it (a switch, a compaction, a notice), not a line the
        prompt took: the lock's release is the moment."""
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)

        async with app._background_input.running():
            async with app._turn_lock:
                HELD["go"].set()
                await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)
                assert shown == []
            await until(lambda: not crew.background())

        assert shown == [False]
        assert (project / "x.txt").read_text() == "42"

    async def test_after_a_command_the_app_took(self, make_crew, project):
        """A line cleared without being sent is no turn: the next line or
        command the app takes is a moment too."""
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)
        app.session.default_buffer.text = "half a line"

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)
            app.session.default_buffer.text = ""
            assert shown == []  # nothing woke it yet

            await app.process_input("/help")
            await until(lambda: not crew.background())

        assert shown == [False]

    async def test_a_command_that_runs_meanwhile_holds_it_until_it_ends(self, make_crew, project):
        """A command holds no turn lock (``/settings``' dialog, open): the
        request waits, its run ``input_required``, until the command ends."""
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)
        on_screen = asyncio.Event()
        closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        async def show_dialog(dialog):
            on_screen.set()
            return await closed  # None: Cancel

        app.session.show_dialog.side_effect = show_dialog

        async with app._background_input.running():
            command = asyncio.create_task(app.process_input("/settings"))
            await asyncio.wait_for(on_screen.wait(), 10)
            HELD["go"].set()
            await until(lambda: bool(shown) or app._background_input.waiting == 1)
            app._background_input.wake()  # a tick
            assert shown == []  # not asked under the command
            assert crew.records()[0].status == RUN_INPUT_REQUIRED

            closed.set_result(None)
            await asyncio.wait_for(command, 10)
            await until(lambda: not crew.background())

        assert shown == [False]
        assert (project / "x.txt").read_text() == "42"

    async def test_not_before_the_prompt_runs(self, make_crew, project):
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)

        HELD["go"].set()
        await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)
        app._background_input.wake()
        assert shown == []

        async with app._background_input.running():
            await until(lambda: not crew.background())

        assert shown == [False]

    async def test_the_status_bar_says_it_needs_you(self, make_crew):
        crew, app = await started_and_held(make_crew)
        app._job_monitor = app._new_job_monitor()
        app.session.default_buffer.text = "half a line"

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)

            assert app._workflow_controller.agents_status_segment == "agents: 1 needs you"

            app.session.default_buffer.text = ""
            app._background_input.wake()
            await until(lambda: not crew.background())


class TestEsc:
    async def test_esc_denies_that_one_call_and_the_run_goes_on(self, make_crew, project):
        crew, app = await started_and_held(
            make_crew,
            researcher=[calls(use("contract_hold", "r1")),
                        calls(use("write_file", "r2", path="x.txt", content="42")),
                        says("Not written.")],
        )
        app.session.dropdown_dialog.return_value = None  # Esc

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: not crew.background())

        assert not (project / "x.txt").exists()
        assert "Permission denied: no rule + user denied" in crew.results_read("researcher")["r2"]
        (record,) = crew.records()
        assert (record.status, record.result) == (RUN_COMPLETED, "Not written.")

    async def test_esc_gives_a_question_an_empty_answer(self, make_crew):
        crew, app = await started_and_held(
            make_crew,
            researcher=[calls(use("contract_hold", "r1")),
                        calls(use("ask_clarification", "r2", question="Which dataset?")),
                        says("No answer.")],
        )
        app.session.show_dialog.return_value = None  # Esc

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: not crew.background())

        (dialog,) = [c.args[0] for c in app.session.show_dialog.call_args_list]
        assert dialog.title == "researcher-1 asks"
        assert dialog.body.startswith("researcher-1 (researcher, run 1) asks:\n\nWhich dataset?")
        assert '"response": ""' in crew.results_read("researcher")["r2"]
        assert crew.records()[0].result == "No answer."


class TestExit:
    """Exiting with a request waiting interrupts its run: after the prompt no
    dialog shows, one on screen is withdrawn by the session's end and not
    answered, and the exit's release ends the run ``interrupted``, to be
    named at the next start."""

    async def test_a_request_waiting_at_exit_interrupts_its_run(self, make_crew, project):
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)
        app.session.default_buffer.text = "half a line"
        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)

        app.session.default_buffer.text = ""
        app._background_input.wake()  # the prompt has ended: nobody is asked
        await asyncio.wait_for(crew.manager.cleanup(), 10)  # the exit's release

        assert shown == []
        (record,) = crew.records()
        assert (record.status, record.told) == (RUN_INTERRUPTED, False)
        assert not (project / "x.txt").exists()

    async def test_a_dialog_on_screen_at_exit_interrupts_its_run(self, make_crew, project):
        crew, app = await started_and_held(make_crew)
        on_screen = asyncio.Event()
        withdrawn = asyncio.get_running_loop().create_future()

        async def dropdown_dialog(**kwargs):
            on_screen.set()
            return await withdrawn  # the session's end cancels it, as thinking-prompt does

        app.session.dropdown_dialog.side_effect = dropdown_dialog
        async with app._background_input.running():
            HELD["go"].set()
            await asyncio.wait_for(on_screen.wait(), 10)
            withdrawn.cancel()  # the app exits with the dialog on screen
        await asyncio.sleep(0.1)
        assert crew.records()[0].status == RUN_INPUT_REQUIRED  # not answered

        await asyncio.wait_for(crew.manager.cleanup(), 10)

        (record,) = crew.records()
        assert (record.status, record.told) == (RUN_INTERRUPTED, False)
        assert not (project / "x.txt").exists()
        assert app.session.dropdown_dialog.await_count == 1

    async def test_a_request_that_was_ready_but_is_asked_after_the_prompt_is_not_shown(
        self, make_crew
    ):
        """One that passed ``ready`` and waited for the engine's lock while the
        prompt ended: no dialog, and it waits for the release to cancel it."""
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)
        request = UserInputRequest(request_id="late", tool_name="ask_clarification", prompt="Which?")

        asking = asyncio.create_task(app._background_input.ask(request))
        await asyncio.sleep(0.05)

        assert (asking.done(), shown) == (False, [])
        assert app.session.show_dialog.await_count == 0  # a question's dialog too
        asking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asking
        HELD["go"].set()
        await asyncio.wait_for(crew.manager.cleanup(), 10)


class TestAStopWhileItsDialogShows:
    async def test_a_run_stopped_while_its_dialog_shows_ends_at_once(self, make_crew):
        """Not a withdrawal: the run's own cancel ends the dialog and the run
        (else a permission prompt would keep the engine's lock, and with it
        every other prompt, until the release gave up on it)."""
        crew, app = await started_and_held(make_crew)
        on_screen = asyncio.Event()

        async def dropdown_dialog(**kwargs):
            on_screen.set()
            await asyncio.Event().wait()

        app.session.dropdown_dialog.side_effect = dropdown_dialog
        async with app._background_input.running():
            HELD["go"].set()
            await asyncio.wait_for(on_screen.wait(), 10)
            start = time.monotonic()
            stopped = await crew.manager.interrupt_background(
                session_id=crew.conversation.session_id,
                user_id=crew.conversation.user_id,
                wait=3,
            )
            took = time.monotonic() - start

        assert [r.run for r in stopped] == ["researcher-1#1"]
        assert crew.records()[0].status == RUN_INTERRUPTED
        assert took < 2, took


class TestAnotherInstancesRequestAndANestedOne:
    async def test_a_request_of_another_instance_waits_for_back(self, make_crew, project):
        team = [
            agent("coordinator", sub_agents=("researcher", "writer")),
            agent("researcher", tools=(contract_hold,), background=True),
            agent("writer", tools=("write_file", contract_hold), background=True),
        ]
        crew = make_crew(
            team,
            coordinator=[calls(delegate("researcher", "Hold.", "c1"),
                               delegate("writer", "Write X.", "c2")), says("Started two.")],
            researcher=[calls(use("contract_hold", "r1")), says("Held.")],
            writer=[calls(use("contract_hold", "w1")),
                    calls(use("write_file", "w2", path="x.txt", content="42")), says("Wrote.")],
        )
        app = await app_on(crew)
        shown = shown_while(app)
        await app.process_input("Go.")
        await asyncio.wait_for(HELD["started"].wait(), 10)

        async with app._background_input.running():
            await app.process_input("/agent researcher-1")  # a view of another instance
            HELD["go"].set()
            await until(lambda: any(r.status == RUN_INPUT_REQUIRED for r in crew.records()))
            app._background_input.wake()
            assert shown == []  # the writer's request waits: not in this view
            assert not (project / "x.txt").exists()

            await app.process_input("/back")
            await until(lambda: not crew.background())

        assert shown == [False]
        assert (project / "x.txt").read_text() == "42"

    async def test_a_blocking_child_of_a_background_run_asks_in_its_parents_view(
        self, make_crew, project
    ):
        team = [
            agent("coordinator", sub_agents=("researcher",)),
            agent("researcher", sub_agents=("helper",), tools=(contract_hold,), background=True),
            agent("helper", tools=("write_file",)),
        ]
        crew = make_crew(
            team,
            coordinator=[calls(delegate("researcher", "Hold.", "c1")), says("Started it.")],
            researcher=[calls(use("contract_hold", "r1")),
                        calls(delegate("helper", "Write X.", "r2")), says("Done.")],
            helper=[calls(use("write_file", "h1", path="x.txt", content="42")), says("Wrote.")],
        )
        app = await app_on(crew)
        shown = shown_while(app)
        app.session.default_buffer.text = "half a line"  # in a view: asked whatever is typed
        await app.process_input("Go.")
        await asyncio.wait_for(HELD["started"].wait(), 10)

        async with app._background_input.running():
            await app.process_input("/agent researcher-1")
            HELD["go"].set()
            await until(lambda: not crew.background())

        assert shown == [False]
        assert app.session.dropdown_dialog.call_args.kwargs["title"] == "helper-1 · Permission"
        assert (project / "x.txt").read_text() == "42"


class TestANoticeWaitsForTheDialog:
    async def test_a_run_that_ends_while_a_background_dialog_shows_is_told_after_it(
        self, make_crew, project
    ):
        crew = make_crew(
            asking_background_team(),
            coordinator=[calls(delegate("researcher", "Write X.", "c1"),
                               delegate("researcher", "Hold.", "c2")),
                         says("Started two."), says("Noted."), says("Noted again.")],
            researcher=[calls(use("write_file", "r1", path="x.txt", content="42")),
                        calls(use("contract_hold", "r2")), says("Held."), says("Wrote.")],
        )
        app = await app_on(crew)
        on_screen, answer = asyncio.Event(), asyncio.get_running_loop().create_future()

        async def dropdown_dialog(**kwargs):
            on_screen.set()
            return await answer

        app.session.dropdown_dialog.side_effect = dropdown_dialog

        def told() -> bool:
            return any("telling the main agent" in line for line in said(app.session, "add_message"))

        async with app._background_notices.running(), app._background_input.running():
            await app.process_input("Go.")
            await asyncio.wait_for(on_screen.wait(), 10)
            HELD["go"].set()
            # The two researchers share one script, so either may take the
            # write and the other the hold: the one that held ends meanwhile,
            # the other still waits on the dialog.
            await until(lambda: sorted(r.status for r in crew.records())
                        == sorted([RUN_COMPLETED, RUN_INPUT_REQUIRED]))
            await asyncio.sleep(0.05)
            assert not app._background_notices.idle()
            assert not told()  # no notice turn under the dialog

            answer.set_result(ALLOW_ONCE_CHOICE)
            await until(lambda: not crew.background())
            await until(told)
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert said(app.session, "add_response")[-1] in ("Noted.", "Noted again.")


def writer_team() -> list:
    """A coordinator and two background types: the researcher writes X and
    then blocks, the writer holds first."""
    return [agent("coordinator", sub_agents=("researcher", "writer")),
            agent("researcher", tools=("write_file", contract_block), background=True),
            agent("writer", tools=("write_file", contract_hold), background=True)]


def both() -> list:
    return [calls(delegate("researcher", "Write X, then block.", "c1"),
                  delegate("writer", "Hold, then go on.", "c2")),
            says("Started two."), says("Noted.")]


class TestWhenADialogCloses:
    """No tick comes in these tests: closing the dialog is the moment."""

    async def test_a_run_that_ended_meanwhile_is_told(self, make_crew):
        crew = make_crew(
            writer_team(),
            coordinator=both(),
            researcher=[calls(use("write_file", "r1", path="x.txt", content="1")),
                        calls(use("contract_block", "r2"))],
            writer=[calls(use("contract_hold", "w1")), says("Held.")],
        )
        app = await app_on(crew)
        gate = asyncio.get_running_loop().create_future()
        dialogs: list[str] = []

        async def dropdown_dialog(**kwargs):
            dialogs.append(kwargs["text"])
            await gate
            return ALLOW_ONCE_CHOICE

        app.session.dropdown_dialog.side_effect = dropdown_dialog
        async with app._background_notices.running(), app._background_input.running():
            await app.process_input("Go.")
            await until(lambda: len(dialogs) == 1)  # researcher-1's, on screen
            HELD["go"].set()
            await until(lambda: crew.records()[1].status == RUN_COMPLETED)  # the writer ends
            await asyncio.sleep(0.05)
            assert not any(
                "telling the main agent" in line for line in said(app.session, "add_message")
            )

            gate.set_result(None)  # answered; researcher-1 then blocks, working on

            await until(lambda: any(
                "telling the main agent" in line for line in said(app.session, "add_message")
            ))
            await asyncio.wait_for(app._background_notices.settled(), 10)

    async def test_the_request_that_waited_for_it_is_asked(self, make_crew, project):
        crew = make_crew(
            writer_team(),
            coordinator=both(),
            researcher=[calls(use("write_file", "r1", path="x.txt", content="1")),
                        calls(use("contract_block", "r2"))],
            writer=[calls(use("contract_hold", "w1")),
                    calls(use("write_file", "w2", path="y.txt", content="2")),
                    says("Wrote Y.")],
        )
        app = await app_on(crew)
        gate = asyncio.get_running_loop().create_future()
        dialogs: list[str] = []

        async def dropdown_dialog(**kwargs):
            dialogs.append(kwargs["text"])
            if len(dialogs) == 1:
                await gate
            return ALLOW_ONCE_CHOICE

        app.session.dropdown_dialog.side_effect = dropdown_dialog
        async with app._background_notices.running(), app._background_input.running():
            await app.process_input("Go.")
            await until(lambda: len(dialogs) == 1)  # researcher-1's, on screen
            HELD["go"].set()  # the writer goes on and asks: it waits for the dialog
            await until(lambda: crew.records()[1].status == RUN_INPUT_REQUIRED)
            assert len(dialogs) == 1

            gate.set_result(None)

            await until(lambda: len(dialogs) == 2)  # the waiting request, at once
            await until(lambda: crew.records()[1].status == RUN_COMPLETED)
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert (project / "y.txt").read_text() == "2"


class TestAskingEndsWithTheRunsPrompt:
    async def test_asking_has_ended_before_the_exit_waits(self, manager, monkeypatch):
        app = app_with(Session())
        seen: list[bool] = []

        async def opening() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                seen.append(app._background_input._running)
                raise

        monkeypatch.setattr(app, "_open_on_startup", opening)

        await app.run()

        assert seen == [False]


class TestAskingEndsWithThePrompt:
    async def test_a_request_that_becomes_ready_after_asking_closed_is_not_shown(
        self, make_crew
    ):
        crew, app = await started_and_held(make_crew)
        shown = shown_while(app)
        app.session.default_buffer.text = "half a line"

        async with app._background_input.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].status == RUN_INPUT_REQUIRED)
            app._background_input.stop_asking()  # the prompt has ended; the exit still unwinds
            app.session.default_buffer.text = ""
            app._background_input.wake()
            await asyncio.sleep(0.05)

            assert shown == []
            assert crew.records()[0].status == RUN_INPUT_REQUIRED
