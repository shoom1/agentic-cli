"""The status bar's agents segment and the ``↻N`` of background notices.

``agents_segment`` (``cli/agents_segment.py``) counts the runs of the open
conversation's background trees that work, wait for a slot or wait on the
user; the job monitor publishes it (``agents_status_segment``) at each tick
and at once when a background run ends, and the controller draws it after
the jobs segment, in the main conversation and in a view. The jobs
segment's ``↻N`` counts the background runs that ended untold with the
finished jobs, and a tick that finds any asks the app to tell them. The app
is a real ``BaseCLIApp`` around the shared contract's crew.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

from agentic_cli.cli.agents_segment import AGENTS_SEGMENT, agents_segment
from agentic_cli.cli.job_monitor import JobMonitor
from agentic_cli.workflow.agents import (
    BACKGROUND,
    BLOCKING,
    RUN_COMPLETED,
    RUN_INPUT_REQUIRED,
    RUN_QUEUED,
    RUN_RUNNING,
    RunRecord,
)
from agentic_cli.workflow.sessions import RunRef
from tests.cli.test_background_notices import (  # noqa: F401
    app_on,
    quiet_app,
    said,
    started_and_held,
)
from tests.workflow.test_subagents_contract import (  # noqa: F401 - fixtures
    HELD,
    backend,
    calls,
    delegate,
    make_crew,
    project,
    says,
    team,
    until,
)


def run(instance: str, status: str, mode: str = BACKGROUND, parent: str | None = None) -> RunRecord:
    """A run record of ``instance``'s first run, ``status``, in ``mode``."""
    agent = instance.rpartition("-")[0]
    return RunRecord(
        ref=RunRef(agent, instance, f"{instance}#1", parent, 2 if parent else 1),
        call_id="c1", title="Work.", status=status, started=datetime(2026, 12, 9), mode=mode,
    )


class TestTheSegment:
    def test_its_opening(self):
        assert AGENTS_SEGMENT == "agents: "

    def test_none_without_a_background_run_at_work(self):
        assert agents_segment([]) is None
        assert agents_segment([run("writer-1", RUN_RUNNING, BLOCKING)]) is None
        assert agents_segment([run("researcher-1", RUN_COMPLETED)]) is None

    def test_working_and_queued(self):
        records = [run("researcher-1", RUN_RUNNING), run("researcher-2", RUN_RUNNING),
                   run("researcher-3", RUN_QUEUED), run("writer-1", RUN_RUNNING, BLOCKING)]

        assert agents_segment(records) == "agents: 2 working · 1 queued"

    def test_one_that_needs_you_alone(self):
        assert agents_segment([run("researcher-1", RUN_INPUT_REQUIRED)]) == "agents: 1 needs you"

    def test_every_state(self):
        records = [run("researcher-1", RUN_RUNNING), run("researcher-2", RUN_QUEUED),
                   run("researcher-3", RUN_INPUT_REQUIRED)]

        assert agents_segment(records) == "agents: 1 working · 1 queued · 1 needs you"

    def test_a_run_under_a_background_run_counts(self):
        records = [run("middle-1", RUN_RUNNING),
                   run("leaf-1", RUN_INPUT_REQUIRED, BLOCKING, parent="middle-1#1"),
                   run("other-1", RUN_RUNNING, BLOCKING, parent="writer-1#1")]

        assert agents_segment(records) == "agents: 1 working · 1 needs you"


class TestTheResumeCue:
    """``↻N``: the finished jobs that wait and the background runs ended untold,
    one count; ``/jobs resume`` is named only for the jobs nothing tells on
    their own, with their count when background runs wait too (it tells none
    of them: they are told on their own)."""

    @pytest.mark.parametrize("waiting, untold, auto, cue", [
        (0, 2, False, "↻2 to resume"),
        (1, 0, False, "↻1: /jobs resume"),
        (1, 1, False, "↻2 to resume (1: /jobs resume)"),
        (2, 1, False, "↻3 to resume (2: /jobs resume)"),
        (1, 1, True, "↻2 to resume"),
    ])
    def test_the_count_and_its_hint(self, waiting, untold, auto, cue):
        controller = SimpleNamespace(is_ready=True, workflow=SimpleNamespace())
        monitor = JobMonitor(
            SimpleNamespace(set_status=lambda text: None), controller,
            settings=SimpleNamespace(job_auto_resume=auto),
        )

        assert monitor._build_segment([], waiting, untold) == cue


def status(app) -> str:
    """The status bar as last drawn."""
    return app.session.set_status.call_args.args[0]


def watched(app) -> JobMonitor:
    """The app's job monitor, as ``run()`` makes it (not ticking: a test ticks it)."""
    monitor = app._job_monitor = app._new_job_monitor()
    return monitor


class TestOnTheStatusBar:
    async def test_a_background_run_at_work_shows_after_the_jobs(self, make_crew):
        crew, app = await started_and_held(make_crew)
        monitor = watched(app)

        await monitor.poll_once()

        assert app._workflow_controller.agents_status_segment == "agents: 1 working"
        assert status(app).endswith("| agents: 1 working | Ctrl+C: cancel | /help: commands")
        HELD["go"].set()
        await until(lambda: not crew.background())

    async def test_its_end_draws_it_gone_at_once(self, make_crew):
        crew, app = await started_and_held(make_crew)
        monitor = watched(app)
        await monitor.poll_once()

        HELD["go"].set()
        await until(lambda: not crew.background())

        assert app._workflow_controller.agents_status_segment is None
        assert "agents:" not in status(app)

    async def test_in_a_view_it_shows_and_the_untold_run_is_counted(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        monitor = watched(app)
        await app.process_input("/agent researcher-1")
        await monitor.poll_once()
        assert status(app).endswith("| agents: 1 working | Ctrl+C: cancel | /back: main")

        HELD["go"].set()
        await until(lambda: not crew.background())
        await monitor.poll_once()

        assert app._workflow_controller.jobs_status_segment == "↻1 to resume"
        assert status(app).endswith("| ↻1 to resume | Ctrl+C: cancel | /back: main")
        await app.process_input("/back")
        await monitor.poll_once()
        assert app._workflow_controller.jobs_status_segment is None

    async def test_a_tick_tells_them_once_the_app_is_idle(self, make_crew):
        crew, app = await started_and_held(make_crew, coordinator=[says("Noted.")])
        monitor = watched(app)
        app.session.default_buffer.text = "typing"

        async with app._background_notices.running():
            HELD["go"].set()
            await until(lambda: not crew.background())
            app.session.default_buffer.text = ""
            await monitor.poll_once()
            await asyncio.wait_for(app._background_notices.settled(), 10)

        assert [r.told for r in crew.records()] == [True]

    async def test_the_default_policy_shows_none(self, make_crew):
        crew = make_crew(
            team(),
            coordinator=[calls(delegate("researcher", "Find X.", "c1")), says("Done.")],
            researcher=[says("X is 42.")],
        )
        app = await app_on(crew)
        monitor = watched(app)
        await app.process_input("Find X.")

        await monitor.poll_once()

        assert app._workflow_controller.agents_status_segment is None
        assert app._workflow_controller.jobs_status_segment is None
        assert "agents:" not in status(app)
        assert not any(line.startswith("↻") for line in said(app.session, "add_message"))
        assert crew.requests("coordinator") == 2
