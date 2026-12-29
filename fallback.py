"""A single, independent provider call. Never switch providers or send messages."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import TYPE_CHECKING

from astrbot.api.event import MessageChain

if TYPE_CHECKING:
    from astrbot.api.provider import LLMResponse, ProviderRequest
    from astrbot.api.star import Context
    from astrbot.core.agent.message import Message


def assistant_text(response: LLMResponse | None) -> str | None:
    if (
        response is None
        or response.role != "assistant"
        or response.is_chunk
        or response.tools_call_name
        or response.tools_call_ids
        or response.tools_call_args
    ):
        return None
    text = response.completion_text
    return text if isinstance(text, str) and text.strip() else None


async def generate_once(
    context: Context,
    provider_id: str,
    request: ProviderRequest,
    timeout: int,
    compacted: list[Message] | None = None,
) -> LLMResponse | None:
    # Never pass the original conversation, provider model override or tool set.
    # The native request still holds pre-reply history at OnLLMResponseEvent.
    async with asyncio.timeout(timeout):
        return await context.llm_generate(
            chat_provider_id=provider_id,
            prompt=request.prompt or "",
            system_prompt=request.system_prompt,
            contexts=(
                deepcopy(request.contexts)
                if compacted is None
                else [message.model_dump() for message in compacted]
            ),
            image_urls=list(request.image_urls or []),
            audio_urls=list(request.audio_urls or []),
            extra_user_content_parts=deepcopy(request.extra_user_content_parts),
            tools=None,
            request_max_retries=1,
        )


def model_match(response: LLMResponse, expected: str | None) -> str:
    """Compare provider-reported model IDs without exposing paths or raw payloads."""
    raw = getattr(response, "raw_completion", None)
    reported = (
        raw.get("model") if isinstance(raw, dict) else getattr(raw, "model", None)
    )
    if not expected or not isinstance(reported, str) or not reported:
        return "unknown"
    return "yes" if reported == expected else "no"


def replace_text(response: LLMResponse, text: str) -> None:
    # completion_text otherwise reads the old message chain preferentially.
    chain = MessageChain().message(text)
    response.result_chain = None
    response.completion_text = text
    response.result_chain = chain
    response.reasoning_content = None
    response.reasoning_signature = None
    response.raw_completion = None
