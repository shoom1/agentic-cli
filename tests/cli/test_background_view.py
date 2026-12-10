"""A background sub-agent's view follows its working run (``cli/agent_view.py``).

``/agent <id>`` of an instance whose run works in the background shows that
run in the view as it goes: what it reported so far, then each event as it
comes (its ``RunEvents``), drawn as a run the user started there is, its
text the reply. The run is not the view's: Ctrl+C stops the showing, not the
run (the view's line says so), ``/back`` leaves without waiting for it, and
``/agent stop`` stops it. Its question or permission prompt shows there at
once, as in a turn. A finished one's view shows its recap, as before.

The app is a real ``BaseCLIApp`` around the shared contract's crew
(``tests/cli/test_background_notices.py::app_on``), its session a fake.
"""

from __future__ import annotations

import asyncio

from agentic_cli.cli.agent_view import BACK_RULE, bind_ctrl_c
from agentic_cli.workflow.agents import (
    INSTANCE_IDLE,
    INSTANCE_STOPPED,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_RUNNING,
)
from agentic_cli.workflow.permissions.prompt import ALLOW_ONCE_CHOICE
from tests.cli.test_background_input import WRITES_X, started_and_held
from tests.cli.test_background_notices import quiet_app, said  # noqa: F401 - fixture
from tests.loop_guard import no_blocking_calls
from tests.workflow.test_subagents_contract import (  # noqa: F401 - fixtures
    HELD,
    backend,
    calls,
    make_crew,
    project,
    says,
    until,
    use,
)

#: What a view following researcher-1's background run says first, and on Ctrl+C.
FOLLOWING = (
    "researcher-1 works in the background: its run shows here as it goes. "
    "Ctrl+C stops showing it, not the run; /agent stop researcher-1 stops the run."
)
NOT_FOLLOWING = "No longer showing researcher-1's run: it works on in the background."
#: The researcher's script: it holds, then answers.
HOLDS = [calls(use("contract_hold", "r1")), says("X is 42.")]


async def followed(app) -> None:
    """Wait until the view no longer shows a run as it goes."""
    await until(lambda: app.agent_view is None or not app.agent_view.following)


class TestItsViewFollowsItsRun:
    async def test_what_it_did_so_far_then_as_it_goes(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)

        with no_blocking_calls():
            await app.process_input("/agent researcher-1")
            assert app.agent_view.following
            HELD["go"].set()
            await until(lambda: not crew.background())
            await followed(app)

        assert FOLLOWING in said(app.session, "add_message")
        assert said(app.session, "add_response")[-1] == "X is 42."  # its text, the reply
        assert crew.instances() == [("researcher-1", INSTANCE_IDLE)]
        assert app.session.message == "researcher-1> "

    async def test_a_finished_ones_view_shows_its_recap_only(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        HELD["go"].set()
        await until(lambda: not crew.background())

        await app.process_input("/agent researcher-1")

        assert not app.agent_view.following
        assert FOLLOWING not in said(app.session, "add_message")

    async def test_ctrl_c_stops_the_showing_not_the_run(self, make_crew):
        from prompt_toolkit.keys import Keys
        from thinking_prompt import ThinkingPromptSession

        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        session = ThinkingPromptSession(message=">>> ")
        assert bind_ctrl_c(session, lambda: app.agent_view) is True
        await app.process_input("/agent researcher-1")

        bound = session.app.key_bindings.get_bindings_for_keys((Keys.ControlC,))
        [binding for binding in bound if binding.filter()][-1].handler(None)  # Ctrl+C
        await followed(app)

        assert said(app.session, "add_message")[-1] == NOT_FOLLOWING
        assert [(r.status, r.cancelled_by) for r in crew.records()] == [(RUN_RUNNING, None)]
        HELD["go"].set()
        await until(lambda: not crew.background())
        assert crew.records()[0].status == RUN_COMPLETED
        assert "X is 42." not in said(app.session, "add_response")  # no longer shown

    async def test_back_leaves_without_waiting_for_the_run(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        await app.process_input("/agent researcher-1")

        await asyncio.wait_for(app.process_input("/back"), 5)

        assert app.agent_view is None
        assert said(app.session, "add_message")[-1] == BACK_RULE
        assert crew.records()[0].status == RUN_RUNNING
        HELD["go"].set()
        await until(lambda: not crew.background())

    async def test_an_exit_stops_the_showing_and_leaves_the_run_to_the_release(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        await app.process_input("/agent researcher-1")

        assert app.agent_view.interrupt() is True
        await followed(app)

        assert [(r.status, r.cancelled_by) for r in crew.records()] == [(RUN_RUNNING, None)]
        HELD["go"].set()
        await until(lambda: not crew.background())

    async def test_opening_the_same_view_again_follows_again(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        await app.process_input("/agent researcher-1")
        assert app.agent_view.stop_following() is True
        await followed(app)

        await app.process_input("/agent researcher-1")

        assert app.agent_view.following
        HELD["go"].set()
        await until(lambda: not crew.background())

    async def test_leaving_waits_for_a_showing_that_was_stopped(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        await app.process_input("/agent researcher-1")
        view = app.agent_view

        assert view.stop_following() is True
        await asyncio.wait_for(view.settled(), 5)

        assert view._following.done()  # not left to unwind after the exit's release
        HELD["go"].set()
        await until(lambda: not crew.background())

    async def test_a_line_typed_next_waits_for_the_showing(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        await app.process_input("/agent researcher-1")
        view = app.agent_view

        assert view._last is view._following  # what a next run waits for (`take`)
        view.stop_following()
        HELD["go"].set()
        await until(lambda: not crew.background())

    async def test_agent_stop_stops_the_run(self, make_crew):
        crew, app = await started_and_held(make_crew, researcher=HOLDS)
        await app.process_input("/agent researcher-1")

        await app.process_input("/agent stop researcher-1")
        await followed(app)

        (record,) = crew.records()
        assert (record.status, record.cancelled_by) == (RUN_CANCELLED, "user")
        assert crew.instances() == [("researcher-1", INSTANCE_STOPPED)]

    async def test_its_prompt_shows_there_at_once_as_in_a_turn(self, make_crew, project):
        crew, app = await started_and_held(make_crew, researcher=WRITES_X)
        app.session.default_buffer.text = "half a line"  # in its view, asked whatever is typed
        open_boxes: list[int] = []

        async def dropdown_dialog(**kwargs):
            open_boxes.append(len([box for box in app.session.boxes if not box.is_finished]))
            return ALLOW_ONCE_CHOICE

        app.session.dropdown_dialog.side_effect = dropdown_dialog

        async with app._background_input.running():
            await app.process_input("/agent researcher-1")
            HELD["go"].set()
            await until(lambda: not crew.background())
            await followed(app)

        assert open_boxes == [0]  # its events box closed for the dialog, as in a turn
        assert app.session.dropdown_dialog.call_args.kwargs["title"] == "researcher-1 · Permission"
        assert (project / "x.txt").read_text() == "42"
        assert said(app.session, "add_response")[-1] == "Done."
