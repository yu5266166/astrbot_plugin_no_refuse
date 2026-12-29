"""Read-only compatibility checks for OutputPro's duplicate filter."""

from __future__ import annotations

from time import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent
    from astrbot.api.star import Context


def _adjacent(event: AstrMessageEvent, owner: str, output: str) -> bool:
    from astrbot.core.star.star_handler import EventType, star_handlers_registry

    handlers = star_handlers_registry.get_handlers_by_event_type(
        EventType.OnDecoratingResultEvent, plugins_name=event.plugins_name
    )
    order = [(h.handler_module_path, h.handler_name) for h in handlers]
    start = order.index((owner, "before_outputpro"))
    return order[start + 1 : start + 3] == [
        (output, "on_decorating_result"),
        (owner, "after_outputpro"),
    ]


def is_duplicate(
    context: Context, event: AstrMessageEvent, text: str, owner: str
) -> bool:
    """Predict only the known, synchronous block path. Never create group state."""
    try:
        meta = context.get_registered_star("astrbot_plugin_outputpro")
        if not meta or not meta.activated or meta.version.lstrip("v") != "2.3.3":
            return False
        result = event.get_result()
        if (
            event._has_send_oper
            or not result
            or not result.is_llm_result()
            or len(result.chain) != 1
            or result.get_plain_text() != text
        ):
            return False
        group = meta.module.StateManager._groups.get(event.get_group_id())
        if not group or text not in group.bot_msgs:
            return False
        plugin = meta.star_cls
        steps = [step.name for step in plugin.pipeline._steps]
        prior = steps[: steps.index("block")]
        block = plugin.cfg.block
        return (
            block.block_reread is True
            and all(name in ("summary", "error") for name in prior)
            and not any(word in text for word in block.block_words)
            and not any(word in text for word in plugin.cfg.error.keywords)
            and (
                block.timeout == 0
                or int(time()) - event.message_obj.timestamp < block.timeout
            )
            and _adjacent(event, owner, meta.module_path)
        )
    except (AttributeError, ImportError, TypeError, ValueError):
        # Optional plugin absent, disabled, reordered or incompatible.
        return False


def is_empty_block(event: AstrMessageEvent) -> bool:
    """OutputPro sets plain_result(\"\"); a cleared or multipart chain is different."""
    from astrbot.core.message.components import Plain

    result = event.get_result()
    return bool(
        not event._has_send_oper
        and result
        and not result.is_llm_result()
        and len(result.chain) == 1
        and isinstance(result.chain[0], Plain)
        and result.chain[0].text == ""
    )
