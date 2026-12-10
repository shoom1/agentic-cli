"""The CLI tells the main agent its background sub-agents ended (``cli/background_notices.py``).

The app is a real ``BaseCLIApp`` around a real manager, the shared
contract's crew (``tests/workflow/test_subagents_contract.py``: ADK on
``FakeAPI``, Deep Agents on ``ScriptedChat``), its session a fake. A
background run that ended is told, in one notice turn drawn as a job's notice
is, as soon as the conversation is open and idle: while the app waits at the
prompt (in a task of its own), else when the running turn ends, on ``/back``,
or when a conversation is opened; never while a turn runs, a view is open or
the input line holds text, and never gated by ``job_auto_resume``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agentic_cli.cli import AppInfo
from agentic_cli.cli import app as app_module
from agentic_cli.cli.agent_view import BACK_RULE
from agentic_cli.cli.app import BaseCLIApp
from agentic_cli.cli.background_notices import ENDED_UNTOLD, ENDED_UNTOLD_ONE
from agentic_cli.cli.conversation import Hold, SwitchParts
from agentic_cli.cli.message_processor import (
    BACKGROUND_TELLING,
    BACKGROUND_TELLING_ONE,
    CANCELLED_LINE,
)
from agentic_cli.workflow.agents import RUN_COMPLETED
from agentic_cli.workflow.agents.envelope import BACKGROUND_NOTICE_HEADER
from agentic_cli.workflow.sessions import get_active_turn
from tests.cli.dialog_fakes import autospec_session, opening_boxes
from tests.loop_guard import no_blocking_calls
from tests.workflow.test_subagents_contract import (  # noqa: F401 - fixtures
    BLOCKING,
    HELD,
    SESSION,
    Crew,
    agent,
    background_team,
    backend,
    calls,
    contract_block,
    contract_let_go,
    delegate,
    make_crew,
    project,
    says,
    until,
    use,
)


@pytest.fixture(autouse=True)
def quiet_app(monkeypatch):
    """No global logging configuration or warning hook left behind."""
    monkeypatch.setattr(app_module, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(app_module, "install_log_filters", lambda: None)


async def app_on(crew: Crew) -> BaseCLIApp:
    """A real app whose controller holds ``crew``'s manager (started, and told
    the app's background-end callback, as a publish tells it), in the crew's
    conversation; its session a fake, its input line empty."""
    await crew.manager.initialize_services()
    app = BaseCLIApp(
        app_info=AppInfo(name="Notice test", version="0"),
        agent_configs=[agent("coordinator")],
        settings=crew.manager.settings,
        session_id=SESSION,
    )
    app.session = opening_boxes(autospec_session())
    app.session.message = ">>> "
    app.session.default_buffer = SimpleNamespace(text="")
    app._workflow_controller._workflow = crew.manager
    app._workflow_controller._watch(crew.manager)
    return app


def said(session, method: str) -> list[str]:
    """What the fake session was told through ``method``, in order."""
    made = getattr(session, method).call_args_list
    return [c.args[1] if method == "add_message" else c.args[0] for c in made]


def letting_team() -> list:
    """A coordinator that can let a held call go, and the background researcher."""
    return [agent("coordinator", sub_agents=("researcher",), tools=(contract_let_go,)),
            background_team()[1]]


async def started_and_held(make_crew, *, coordinator=(), team=None, **crew_args):
    """A crew whose coordinator started ``researcher-1`` in the background,
    held at its ``contract_hold`` call, and its app (the first turn typed)."""
    crew = make_crew(
        team or background_team(),
        coordinator=[calls(delegate("researcher", "Find X.", "c1")), says("Started it."),
                     *coordinator],
        researcher=[calls(use("contract_hold", "r1")), says("X is 42.")],
        **crew_args,
    )
    app = await app_on(crew)
    await app.process_input("Find X.")
    await asyncio.wait_for(HELD["started"].wait(), 10)
    return crew, app


class TestWhileTheAppWaits:
    """At the prompt, idle: a run's end tells the main agent at once, in a
    task of its own, drawn above the prompt."""

    async def test_a_run_that_ends_is_told_at_once(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("X is 42, it says.")])
        assert app.settings.job_auto_resume is False  # not gated by it

        async with app._background_notices.running():
            HELD["go"].set()
            await until(lambda: crew.manager.untold_background() == [] and crew.records()[0].told)
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert said(app.session, "add_message")[-1] == BACKGROUND_TELLING_ONE.format(
            runs=f"researcher-1 ({RUN_COMPLETED})"
        )
        assert said(app.session, "add_response")[-2:] == ["Started it.", "X is 42, it says."]
        assert crew.last_message("coordinator").startswith(BACKGROUND_NOTICE_HEADER)
        assert app._conversation.turned is True

    async def test_it_runs_in_the_apps_context_not_the_runs(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        seen: list[object] = []
        tell = app._background_notices.tell

        async def spying() -> int:
            seen.append(get_active_turn())  # a background run's context holds its turn
            return await tell()

        app._background_notices.tell = spying

        async with app._background_notices.running():
            HELD["go"].set()
            await until(lambda: crew.records()[0].told)
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert seen == [None]

    async def test_not_while_the_input_line_holds_text(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        app.session.default_buffer.text = "half a line"

        async with app._background_notices.running():
            HELD["go"].set()
            await until(lambda: not crew.background())
            app._background_notices.due()  # a tick
            assert not app._background_notices.telling
            assert [r.told for r in crew.records()] == [False]

            app.session.default_buffer.text = ""
            app._background_notices.due()  # the next tick
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert [r.told for r in crew.records()] == [True]
        assert said(app.session, "add_response")[-1] == "Noted."

    async def test_not_before_the_prompt_runs(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("[never asked]")])

        HELD["go"].set()
        await until(lambda: not crew.background())
        app._background_notices.due()

        assert not app._background_notices.telling
        assert [r.told for r in crew.records()] == [False]

    async def test_ctrl_c_stops_its_turn(self, make_crew):
        from prompt_toolkit.keys import Keys
        from thinking_prompt import ThinkingPromptSession

        crew, app = await started_and_held(
            make_crew, team=[agent("coordinator", sub_agents=("researcher",),
                                   tools=(contract_block,)), background_team()[1]],
            coordinator=[calls(use("contract_block", "n1")), says("[never asked]")],
        )
        session = ThinkingPromptSession(message=">>> ")
        assert app._background_notices.bind_ctrl_c(session) is True

        def runs_on_ctrl_c():
            bound = session.app.key_bindings.get_bindings_for_keys((Keys.ControlC,))
            return [binding for binding in bound if binding.filter()][-1].handler

        assert runs_on_ctrl_c().__name__ == "cancel"  # thinking-prompt's own, when idle
        async with app._background_notices.running():
            HELD["go"].set()
            await asyncio.wait_for(BLOCKING["started"].wait(), 10)
            runs_on_ctrl_c()(None)
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert said(app.session, "add_message")[-1] == CANCELLED_LINE
        assert [r.told for r in crew.records()] == [True]  # marked as its turn started
        assert runs_on_ctrl_c().__name__ == "cancel"

    async def test_leaving_the_prompt_stops_a_notice_turn(self, make_crew):
        crew, app = await started_and_held(
            make_crew, team=[agent("coordinator", sub_agents=("researcher",),
                                   tools=(contract_block,)), background_team()[1]],
            coordinator=[calls(use("contract_block", "n1")), says("[never asked]")],
        )

        async def leave_the_prompt() -> None:
            async with app._background_notices.running():
                HELD["go"].set()
                await asyncio.wait_for(BLOCKING["started"].wait(), 10)
                assert app._background_notices.telling

        try:
            await asyncio.wait_for(leave_the_prompt(), 10)
        finally:
            for task in asyncio.all_tasks():  # a notice left running must not outlive the test
                if task.get_name() == "background notice":
                    task.cancel()

        assert said(app.session, "add_message")[-1] == CANCELLED_LINE

    async def test_a_view_waits_for_a_notice_turn_to_settle(self, make_crew):
        crew, app = await started_and_held(
            make_crew, team=[agent("coordinator", sub_agents=("researcher",),
                                   tools=(contract_block,)), background_team()[1]],
            coordinator=[calls(use("contract_block", "n1")), says("[never asked]")],
        )

        async with app._background_notices.running():
            HELD["go"].set()
            await asyncio.wait_for(BLOCKING["started"].wait(), 10)
            opening = asyncio.create_task(app.process_input("/agent researcher-1"))
            done, _ = await asyncio.wait({opening}, timeout=0.3)
            assert not done and app.agent_view is None  # waiting for the notice turn

            app._background_notices.stop()
            await asyncio.wait_for(opening, 10)

        assert app.agent_view is not None

    async def test_it_blocks_no_event_loop(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])

        async with app._background_notices.running():
            with no_blocking_calls():
                HELD["go"].set()
                await until(lambda: not crew.background())
                await asyncio.wait_for(app._background_notices.settled(), 10)

        assert said(app.session, "add_response")[-1] == "Noted."


class TestAfterATurn:
    async def test_a_run_that_ends_during_a_turn_is_told_when_it_ends(self, make_crew):
        crew, app = await started_and_held(
            make_crew, team=letting_team(),
            coordinator=[calls(use("contract_let_go", "c2")), says("Let it go."),
                         says("X is 42, it says.")],
        )

        async with app._background_notices.running():
            await app.process_input("Let it go.")
            # Told in the turn's handler: no task of its own was ever made.
            assert app._background_notices._task is None

        assert said(app.session, "add_response")[-3:] == [
            "Started it.", "Let it go.", "X is 42, it says.",
        ]
        assert [r.told for r in crew.records()] == [True]

    async def test_runs_that_end_during_the_notice_are_the_next_notice(self, make_crew):
        """The first run ends (during the turn, told at its end; or after it,
        told at once), its notice lets the second go, and the second, ended
        while the main agent read the first, is the next notice."""
        crew = make_crew(
            letting_team(),
            coordinator=[calls(delegate("researcher", "Find X.", "c1"),
                               delegate("researcher", "Find Y.", "c2")),
                         says("Started two."),
                         calls(use("contract_let_go", "n1")), says("One is back."),
                         says("The other is back.")],
            researcher=[says("X is 42."), calls(use("contract_hold", "r1")), says("Y is 7.")],
        )
        app = await app_on(crew)

        async with app._background_notices.running():
            await app.process_input("Find X and Y.")
            await until(lambda: [r.told for r in crew.records()] == [True, True])
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert said(app.session, "add_response")[-3:] == [
            "Started two.", "One is back.", "The other is back.",
        ]
        assert [r.told for r in crew.records()] == [True, True]


class TestWhileACommandRuns:
    """A line or command being handled makes the app not idle, though it
    holds no turn lock (``/settings``' dialog, the ``/resume`` picker): a run
    that ends meanwhile is told once the command has ended."""

    async def test_a_run_that_ends_under_the_settings_dialog_is_told_after_it(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        on_screen = asyncio.Event()
        closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        async def show_dialog(dialog):
            on_screen.set()
            return await closed  # None: Cancel

        app.session.show_dialog.side_effect = show_dialog

        async with app._background_notices.running():
            command = asyncio.create_task(app.process_input("/settings"))
            await asyncio.wait_for(on_screen.wait(), 10)
            HELD["go"].set()
            await until(lambda: not crew.background())
            app._background_notices.due()  # a tick
            assert not app._background_notices.telling  # nothing under the dialog
            assert [r.told for r in crew.records()] == [False]

            closed.set_result(None)
            await asyncio.wait_for(command, 10)
            await until(lambda: crew.records()[0].told)
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert said(app.session, "add_response")[-1] == "Noted."


class TestInAView:
    async def test_it_waits_in_a_view_and_back_tells_it(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])

        async with app._background_notices.running():
            await app.process_input("/agent researcher-1")
            HELD["go"].set()
            await until(lambda: not crew.background())
            app._background_notices.due()
            assert not app._background_notices.telling
            assert [r.told for r in crew.records()] == [False]

            await app.process_input("/back")

        assert said(app.session, "add_message")[-2:] == [
            BACK_RULE, BACKGROUND_TELLING_ONE.format(runs="researcher-1 (completed)"),
        ]
        assert said(app.session, "add_response")[-1] == "Noted."
        assert [r.told for r in crew.records()] == [True]


class TestWhenTheConversationOpens:
    async def test_the_startup_names_them(self, make_crew):
        crew = make_crew(
            background_team(),
            coordinator=[calls(delegate("researcher", "Find X.", "c1"),
                               delegate("researcher", "Find Y.", "c2")), says("Started two.")],
            researcher=[calls(use("contract_hold", "r1")), calls(use("contract_hold", "r2")),
                        says("X is 42."), says("Y is 7.")],
        )
        app = await app_on(crew)
        await app.process_input("Find X and Y.")
        HELD["go"].set()
        await until(lambda: not crew.background())

        await app._name_its_waiting_jobs()

        assert said(app.session, "add_message")[-1] == ENDED_UNTOLD.format(count=2)

    async def test_the_startup_names_one(self, make_crew):
        crew, app = await started_and_held(make_crew)
        HELD["go"].set()
        await until(lambda: not crew.background())

        await app._name_its_waiting_jobs()

        assert said(app.session, "add_message")[-1] == ENDED_UNTOLD_ONE

    async def test_the_startup_tells_them_once_the_turn_lock_is_let_go(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        HELD["go"].set()
        await until(lambda: not crew.background())
        app.session.app = SimpleNamespace(is_running=True)

        async with app._background_notices.running():
            await app._open_on_startup()  # no tick runs here: its own due() starts it
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert [r.told for r in crew.records()] == [True]
        assert said(app.session, "add_response")[-1] == "Noted."

    async def test_an_opened_conversation_tells_them(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        HELD["go"].set()
        await until(lambda: not crew.background())

        await app._tell_its_finished_jobs()  # what /resume runs once it opened one

        assert said(app.session, "add_response")[-1] == "Noted."
        assert [r.told for r in crew.records()] == [True]


class TestANoticeThatCannotStart:
    async def test_it_is_said_once_for_the_same_runs(self, make_crew, monkeypatch):
        crew, app = await started_and_held(make_crew, coordinator=[says("[never asked]")])
        HELD["go"].set()
        await until(lambda: not crew.background())

        async def unreadable(conversation):
            raise OSError("the store is gone")

        monkeypatch.setattr(crew.manager, "load_agents", unreadable)
        first = await app._background_notices.tell()
        again = await app._background_notices.tell()

        assert (first, again) == (0, 0)
        assert said(app.session, "add_error") == ["Workflow error: the store is gone"]
        assert [r.told for r in crew.records()] == [False]
        assert crew.requests("coordinator") == 2

    async def test_a_user_turn_clears_it_and_the_next_tell_tries_again(self, make_crew, monkeypatch):
        crew, app = await started_and_held(
            make_crew, coordinator=[says("Hi."), says("Noted.")]
        )
        HELD["go"].set()
        await until(lambda: not crew.background())
        real = crew.manager.load_agents
        calls_made: list[int] = []

        async def once_unreadable(conversation):
            calls_made.append(1)
            if len(calls_made) == 1:
                raise OSError("the store is gone")
            await real(conversation)

        monkeypatch.setattr(crew.manager, "load_agents", once_unreadable)
        assert await app._background_notices.tell() == 0
        assert [r.told for r in crew.records()] == [False]

        await app.process_input("Hello")  # a user turn, then the after-turn tell

        assert said(app.session, "add_response")[-2:] == ["Hi.", "Noted."]
        assert [r.told for r in crew.records()] == [True]

    async def test_the_tick_makes_no_task_for_a_stuck_set(self, make_crew, monkeypatch):
        crew, app = await started_and_held(make_crew, coordinator=[says("[never asked]")])
        HELD["go"].set()
        await until(lambda: not crew.background())

        async def unreadable(conversation):
            raise OSError("the store is gone")

        monkeypatch.setattr(crew.manager, "load_agents", unreadable)
        assert await app._background_notices.tell() == 0

        async with app._background_notices.running():
            app._background_notices.due()  # the tick
            assert app._background_notices._task is None

    async def test_a_switch_forgets_it(self, make_crew, monkeypatch):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        HELD["go"].set()
        await until(lambda: not crew.background())
        real = crew.manager.load_agents
        failing = [True]

        async def unreadable_while(conversation):
            if failing[0]:
                raise OSError("the store is gone")
            await real(conversation)

        monkeypatch.setattr(crew.manager, "load_agents", unreadable_while)
        assert await app._background_notices.tell() == 0
        failing[0] = False
        assert await app._background_notices.tell() == 0  # still remembered

        core = app._conversation
        core._make(
            Hold(SESSION, app._place(), None),
            SwitchParts(workflow=None, processor=SimpleNamespace(reset=lambda: None),
                        tracker=None, propose=None, status=None),
            moved=False, opened_empty=False, deferred=False,
        )

        assert await app._background_notices.tell() == 1


class TestADeliveredNotice:
    async def test_it_counts_as_written(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        HELD["go"].set()
        await until(lambda: not crew.background())
        app._conversation.written = False

        assert await app._background_notices.tell() == 1

        assert app._conversation.written is True


class TestTwoAtOnce:
    async def test_two_runs_that_ended_are_one_notice(self, make_crew):
        crew = make_crew(
            background_team(),
            coordinator=[calls(delegate("researcher", "Find X.", "c1"),
                               delegate("researcher", "Find Y.", "c2")),
                         says("Started two."), says("Both are back.")],
            researcher=[calls(use("contract_hold", "r1")), calls(use("contract_hold", "r2")),
                        says("X is 42."), says("Y is 7.")],
        )
        app = await app_on(crew)
        await app.process_input("Find X and Y.")
        HELD["go"].set()
        await until(lambda: not crew.background())
        untold = [r.ref.instance for r in crew.manager.untold_background()]

        assert await app._background_notices.tell() == 1

        assert said(app.session, "add_message")[-1] == BACKGROUND_TELLING.format(
            runs=", ".join(f"{instance} (completed)" for instance in untold)
        )
        assert said(app.session, "add_response")[-1] == "Both are back."
