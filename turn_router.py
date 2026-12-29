"""Adapt only the first model step of one admitted native chat turn."""

from contextlib import aclosing
from inspect import isasyncgenfunction

from astrbot.api.provider import LLMResponse


def bind_first_step(event, run, request, route, on_compacted) -> bool:
    """Use 4.30.x's per-turn runner, never a shared provider or runner class."""
    turn = getattr(run.context, "_output_turn", None)
    session = getattr(turn, "session", None)
    runner = getattr(session, "_runner", None)
    if (
        not runner
        or getattr(session, "is_main", False) is not True
        or getattr(session, "active_turn", None) is not turn
        or getattr(run.context, "event", None) is not event
        or getattr(turn.input, "event", None) is not event
        or not getattr(turn.input, "send_to_user", False)
        or getattr(runner, "run_context", None) is not run
        or getattr(runner, "req", None) is not request
        or getattr(runner, "streaming", True)
        or not callable(getattr(runner, "_is_stop_requested", None))
    ):
        return False
    inner = getattr(runner, "_iter_llm_responses", None)
    outer = getattr(runner, "_iter_llm_responses_with_fallback", None)
    if (
        not isasyncgenfunction(inner)
        or not isasyncgenfunction(outer)
        or "_iter_llm_responses" in vars(runner)
        or "_iter_llm_responses_with_fallback" in vars(runner)
    ):
        return False

    manager = getattr(runner, "request_context_manager", None)
    revision = getattr(manager, "revision", None)
    initial_messages = run.messages

    async def first_step():
        # A tool, follow-up or subsequent step must use the untouched runner.
        if vars(runner).get("_iter_llm_responses_with_fallback") is first_step:
            del runner._iter_llm_responses_with_fallback
        # AstrBot compacts after on_agent_begin, without updating req.contexts.
        # Snapshot before the runner can stage an assistant reply in this list.
        messages = run.messages
        if (
            (
                messages is not initial_messages
                or getattr(manager, "revision", None) != revision
            )
            and messages
            and messages[-1].role == "user"
        ):
            start = int(
                bool(request.system_prompt)
                and messages[0].role == "system"
                and messages[0].content == request.system_prompt
            )
            on_compacted(messages[start:-1])
        # The native loop continues on exceptions and role=err. A private marker
        # ends its candidate loop even when the designated provider fails. The
        # marker is consumed here and never reaches history or response hooks.
        marker = LLMResponse(role="assistant", completion_text="")
        terminal = None

        async def attempt(*args, **kwargs):
            nonlocal terminal
            emitted = False
            try:
                async with aclosing(inner(*args, **kwargs)) as responses:
                    async for reply in responses:
                        if not emitted and not reply.is_chunk and reply.role == "err":
                            terminal = await route(runner, reply, None)
                            if terminal is not None:
                                yield marker
                                return
                        emitted = True
                        yield reply
            except Exception as exc:
                if emitted or terminal is not None:
                    raise
                terminal = await route(runner, None, exc)
                if terminal is None:
                    raise
                yield marker

        runner._iter_llm_responses = attempt
        try:
            async with aclosing(outer()) as results:
                async for result in results:
                    if result is marker:
                        if terminal.role == "assistant":
                            # The failed native attempt already recorded its own
                            # failure. The new, non-streaming reply is complete.
                            status = getattr(runner, "_message_status", None)
                            if hasattr(type(status), "COMPLETED"):
                                runner._message_status = type(status).COMPLETED
                        yield terminal
                        return
                    yield result
        finally:
            if vars(runner).get("_iter_llm_responses") is attempt:
                del runner._iter_llm_responses

    runner._iter_llm_responses_with_fallback = first_step
    return True
