"""A provider's context overflow on ADK: recovered once, or one clear answer.

The summary and the fit guard keep a request within the model's window by
estimate, and an estimate can be wrong. A model call the provider refuses as
too long (``context.is_context_overflow``: each provider's status, code or
wording) reaches ``OverflowPlugin.on_model_error_callback``:

- **The main agent** summarizes its conversation now, as ADK does before a
  model call (a compaction event through ``compact_session``, whatever the
  saving), so later calls carry the summary; then the request is retried once
  as every later call will be: the summary, then the turns it kept
  (``WrittenSummary.kept_turns``, ``fit_guard_plugin.keep_newest_turns``). A
  summary that fails is one warning a turn, as one before a model call is.
  The memory index and the roster of sub-agents that open the request stay
  first in the retry, with the summary, and all are folded into its first
  user text.
- **A sub-agent** (on its own runner, whose chain has this plugin without a
  main agent) never summarizes; nor does the main agent when the summary
  covers nothing the request holds. The request is then retried with its
  oldest whole turns left out down to half the budget
  (``fit_guard_plugin.drop_turns``); a sub-agent run's task message, its
  invocation's user content (``task_of``), is never among them, nor its instance's brief
  (``keep_task``).
- The retry is built from the request as the fit guard saw it
  (``FitGuardPlugin.request_as_seen``, this call's own copy, never a parallel
  call's), without the model's context cache: a model's adapter may have
  rewritten the request in place (Gemini's cache moves the system
  instruction, the tools and the cached contents out of it). Without a copy,
  it is built from the request the error callback received.
  It runs on the agent's own model
  (``get_invocation_context().agent.canonical_model``), and its answer is the
  call's, marked with how long the retry took (``call_clock.mark_latency``),
  as Deep Agents times each model call: its usage counts the retry. Plugins'
  ``before_model_callback``\\ s do not run for it: the request was already
  built and checked. The turns it leaves out are reported as the fit guard
  reports its own, once a turn.

When the retry is refused as too long too, or nothing could be left out (the
newest turn alone is too long), an agent that replies to the user (the main
agent, or a chat-mode agent it transferred the conversation to: a native ADK
YAML app's) answers with an error response, ``error_code="CONTEXT_OVERFLOW"``
and the clear text (``context.overflow_message``), never with model text,
which ADK would store as its reply; ``ADKEventProcessor`` turns it into the
turn's one ``ERROR``. Only the main agent summarizes: an agent it transferred
to is retried without the oldest turns. A
sub-agent's call is answered with an error response too, ``CONTEXT_OVERFLOW``
and the sub-agent's warning (``context.subagent_overflow_message``): its
run's event processor keeps it as the run's failure, the run ends ``failed``
with it, and its parent reads it in the run's envelope, as on Deep Agents;
the user is warned once, by the framework's delegation
(``agents/delegate.py``). Any other error of the retry propagates.

An overflow an OpenAI Responses model reports in its answer (``status:
failed``) instead of raising reaches ``after_model_callback`` as an error
response: it gets the same answer, without a retry.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import TYPE_CHECKING

from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from agentic_cli.logging import Loggers
from agentic_cli.workflow import live_events
from agentic_cli.workflow.adk.call_clock import mark_latency
from agentic_cli.workflow.adk.fit_guard_plugin import (
    brief_of,
    drop_turns,
    fold_summary,
    is_summary,
    keep_newest_turns,
    overhead_tokens,
    protected_head,
    report_trim,
    task_of,
)
from agentic_cli.workflow.context import (
    OVERFLOW_ERROR_CODE,
    SUMMARY_FAILED,
    SUMMARY_FAILED_CODE,
    is_context_overflow,
    is_overflow_text,
    overflow_message,
    subagent_overflow_message,
)
from agentic_cli.workflow.events import WorkflowEvent

if TYPE_CHECKING:
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.models.llm_request import LlmRequest

    from agentic_cli.models import ProviderKind
    from agentic_cli.workflow.adk.compaction import WrittenSummary
    from agentic_cli.workflow.adk.fit_guard_plugin import FitGuardPlugin
    from agentic_cli.workflow.context import ContextBudget

logger = Loggers.workflow()

#: The plugin's name, which ADK's plugin manager names when it wraps an error
#: the plugin raised.
OVERFLOW_PLUGIN = "context_overflow"
#: How that wrapper starts: ``RuntimeError("Error in plugin 'context_overflow'
#: during …")``, with the error as its ``__cause__`` (contract-tested). The
#: manager unwraps it (``manager._plugin_cause``).
OVERFLOW_PLUGIN_FAILED = f"Error in plugin '{OVERFLOW_PLUGIN}'"


class OverflowPlugin(BasePlugin):
    """Answers a context overflow (see the module docstring).

    Args:
        root: The main agent's name; None in a sub-agent type's chain, which
            has no main agent.
        reply_agents: The agents that reply to the user besides the root (a
            chat-mode agent it transfers to): their overflow is the turn's
            clear error too.
        budgets: Each agent's context budget, by name. An agent not named
            here is left to ADK.
        kinds: Each agent's provider kind, by name.
        models: Each agent's model reference, as the user is told it, by name.
        summarize_now: Summarizes the main agent's conversation now, given
            the failed call's context; returns the summary written, or None
            when nothing was summarized; raises when the summary failed.
        fit_guard: The app's fit guard, whose copy of each request a retry
            is built from; without one, the request the callback is given.
        keep_task: Whether a trimmed retry keeps its task message (its
            invocation's user content) and its instance's brief whatever it
            leaves out: a sub-agent
            type's chain, whose runs each start from one.
    """

    def __init__(
        self,
        *,
        root: str | None,
        reply_agents: Collection[str] = (),
        budgets: Mapping[str, "ContextBudget"],
        kinds: Mapping[str, "ProviderKind"],
        models: Mapping[str, str],
        summarize_now: Callable[["CallbackContext"], Awaitable["WrittenSummary | None"]],
        fit_guard: "FitGuardPlugin | None" = None,
        keep_task: bool = False,
    ) -> None:
        super().__init__(name=OVERFLOW_PLUGIN)
        self._keep_task = keep_task
        self._root = root
        # The agents whose overflow is the turn's clear error.
        self._replying = frozenset({*reply_agents, *([root] if root is not None else [])})
        self._budgets = dict(budgets)
        self._kinds = dict(kinds)
        self._models = dict(models)
        self._summarize_now = summarize_now
        self._fit_guard = fit_guard

    async def on_model_error_callback(
        self,
        *,
        callback_context: "CallbackContext",
        llm_request: "LlmRequest",
        error: Exception,
    ) -> LlmResponse | None:
        agent = callback_context.agent_name
        budget, kind = self._budgets.get(agent), self._kinds.get(agent)
        if budget is None or kind is None or not is_context_overflow(error):
            return None
        logger.info("adk_context_overflow", agent=agent, error_type=type(error).__name__)
        summary = await self._summary(callback_context) if agent == self._root else None
        request = self._as_seen(callback_context, llm_request)
        dropped = 0
        if summary is not None:
            # What every later call sends: the summary, then the turns it kept.
            contents, dropped = keep_newest_turns(request.contents, summary.kept_turns)
        if not dropped:
            contents, dropped = drop_turns(
                request.contents,
                target_tokens=budget.budget // 2 - overhead_tokens(request, kind),
                kind=kind,
                task=task_of(callback_context) if self._keep_task else None,
                brief=brief_of(callback_context.session.events) if self._keep_task else None,
            )
        if not dropped:
            return self._does_not_fit(agent)
        if summary is not None:
            contents = _with_summary(contents, summary.text)
        report_trim(len(request.contents), len(contents), agent, dropped)
        # The index, the roster and a summary that open the retry join the next user text.
        contents = fold_summary(contents)
        retry = request.model_copy(update={"contents": contents})
        model = callback_context.get_invocation_context().agent.canonical_model
        started = time.perf_counter()
        try:
            async with contextlib.aclosing(
                model.generate_content_async(retry, stream=False)
            ) as responses:
                async for response in responses:
                    logger.info("adk_context_overflow_retried", agent=agent,
                                turns_dropped=dropped, summarized=summary is not None)
                    mark_latency(response, (time.perf_counter() - started) * 1000)
                    return response
        except Exception as again:
            if not is_context_overflow(again):
                raise
        return self._does_not_fit(agent)

    async def after_model_callback(
        self, *, callback_context: "CallbackContext", llm_response: LlmResponse
    ) -> LlmResponse | None:
        agent = callback_context.agent_name
        code = llm_response.error_code
        if agent not in self._budgets or code is None or code == OVERFLOW_ERROR_CODE:
            return None
        if not is_overflow_text(llm_response.error_message or ""):
            return None
        logger.info("adk_context_overflow", agent=agent, error_type=str(code))
        return self._does_not_fit(agent)

    async def _summary(self, callback_context: "CallbackContext") -> "WrittenSummary | None":
        """The main agent's conversation summarized now, or None.

        A summary that failed is one warning a turn, as one before a model
        call is, and the retry goes on without it.
        """
        try:
            return await self._summarize_now(callback_context)
        except Exception as error:  # noqa: BLE001 - the retry goes on without it
            logger.debug("adk_overflow_summary_failed", error_type=type(error).__name__,
                         error=str(error))
            live = live_events.current()
            if live is not None and live.first(SUMMARY_FAILED_CODE):
                live.emit(WorkflowEvent.error(
                    SUMMARY_FAILED, error_code=SUMMARY_FAILED_CODE, recoverable=True
                ))
            return None

    def _as_seen(
        self, callback_context: "CallbackContext", llm_request: "LlmRequest"
    ) -> "LlmRequest":
        """The failed call's request as the fit guard saw it (or, without its
        copy, as this callback received it), without the context cache."""
        update: dict = {"cache_config": None, "cache_metadata": None}
        seen = self._fit_guard.request_as_seen(callback_context) if self._fit_guard else None
        if seen is not None:
            contents, config = seen
            update["contents"] = list(contents)
            if config is not None:
                update["config"] = config.model_copy()
        return llm_request.model_copy(update=update)

    def _does_not_fit(self, agent: str) -> LlmResponse:
        """The answer once nothing more can make the request fit: an error
        response, the turn's clear text for an agent that replies, the
        sub-agent's warning for any other."""
        model = self._models.get(agent, "the model")
        message = (
            overflow_message(model) if agent in self._replying
            else subagent_overflow_message(agent, model)
        )
        return LlmResponse(error_code=OVERFLOW_ERROR_CODE, error_message=message)


def _with_summary(contents: list[types.Content], summary: str) -> list[types.Content]:
    """``contents`` with ``summary`` in place of the one they open with, after the index and the roster.

    The memory index and the roster, when the contents open with them, stay first. The summary
    stands for the one they open with, and is folded as the fit guard folds
    (``fold_summary``), so no provider sees one more user message in a row.
    """
    head = protected_head(contents)
    index = head[:-1] if head and is_summary(head[-1]) else head
    rest = list(contents[len(index):])
    if rest and is_summary(rest[0]):
        remainder = list(rest[0].parts or [])[1:]
        rest = ([rest[0].model_copy(update={"parts": remainder})] if remainder else []) + rest[1:]
    return fold_summary(
        [*index, types.Content(role="user", parts=[types.Part.from_text(text=summary)]), *rest]
    )
