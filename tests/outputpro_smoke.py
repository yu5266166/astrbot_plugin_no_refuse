"""Offline integration with installed OutputPro 2.3.3 and AstrBot. No sends."""

import unittest
from time import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import astrbot_plugin_outputpro.main as output
from astrbot.api.event import AstrMessageEvent
from astrbot.api.platform import MessageType
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.core.message.message_event_result import ResultContentType
from astrbot.core.star.star import star_map
from astrbot_plugin_outputpro.core.config import PipelineConfig

from astrbot_plugin_no_refuse.main import NoRefusePlugin


class OutputTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.text = "今天的活动安排在下午三点。"
        self.cfg = NS(
            pipeline=PipelineConfig(
                {
                    "lock_order": True,
                    "steps": ["error", "block"],
                    "llm_steps": ["block"],
                }
            ),
            block=NS(block_reread=True, timeout=0, block_words=["拦截词"]),
            error=NS(keywords=["报错词"], forward_umo="", custom_msg=""),
            admins_id=[],
        )
        self.out = output.OutputPlugin.__new__(output.OutputPlugin)
        self.out.cfg = self.cfg
        self.out.pipeline = output.Pipeline(self.cfg)
        self.meta = NS(
            activated=True,
            version="v2.3.3",
            module=output,
            module_path=output.__name__,
            star_cls=self.out,
        )
        self.context = NS(
            get_config=lambda umo: {},
            get_registered_star=lambda name: self.meta,
            get_all_providers=lambda: [NS(meta=lambda: NS(id="target"))],
            get_current_chat_provider_id=AsyncMock(return_value="primary"),
            llm_generate=AsyncMock(
                return_value=LLMResponse(role="assistant", completion_text=self.text)
            ),
        )
        self.plugin = NoRefusePlugin(self.context, {"backup_provider": "target"})
        self.enterContext(patch.object(output.StateManager, "_groups", {}))
        for module in (output.__name__, NoRefusePlugin.__module__):
            self.enterContext(
                patch.object(star_map[module], "name", module.split(".")[0])
            )

    async def turn(
        self, gid="group", *, normal=False, early=False, primary="我无法继续。"
    ):
        msg = NS(
            type=MessageType.GROUP_MESSAGE if gid else MessageType.FRIEND_MESSAGE,
            group_id=gid,
            self_id="bot",
            sender=NS(user_id="sender", nickname="test"),
            message=[],
            timestamp=int(time()),
        )
        event = AstrMessageEvent("test", msg, NS(id="qq", name="qq"), gid or "sender")
        event.is_at_or_wake_command = True
        event.plugins_name = ["astrbot_plugin_outputpro", "astrbot_plugin_no_refuse"]
        await self.plugin.prepare(event)
        req = ProviderRequest(prompt="test")
        req.conversation = NS(cid="test")
        event.set_extra("provider_request", req)
        await self.plugin.capture(event, req)
        reply = LLMResponse(
            role="assistant", completion_text=self.text if normal else primary
        )
        if early:
            reply = LLMResponse(role="err", completion_text="Error code: 400")
            await self.plugin._try_replace(event, reply, early_rule="http-400")
        else:
            await self.plugin.handle_reply(event, reply)
        self.assertEqual(reply.completion_text, self.text)
        event.set_result(
            event.plain_result(self.text).set_result_content_type(
                ResultContentType.LLM_RESULT
            )
        )
        return event

    async def decorate(self, event):
        await self.plugin.before_outputpro(event)
        await self.out.on_decorating_result(event)
        await self.plugin.after_outputpro(event)
        return event.get_result().get_plain_text()

    async def test_fuzzy_redirect_before_output_filters(self):
        self.cfg.block.block_words = ["话题"]
        for gid in ("group", ""):
            event = await self.turn(gid, primary="我们换个合适的话题继续聊吧。")
            self.assertEqual(await self.decorate(event), self.text)
        self.assertEqual(self.context.llm_generate.await_count, 2)

    async def test_duplicate_only_once(self):
        for gid in ("group", ""):
            self.assertEqual(await self.decorate(await self.turn(gid)), self.text)
            event = await self.turn(gid, early=True)
            self.assertIn("换一种问法", await self.decorate(event))
            event.set_result(event.plain_result(""))
            await self.plugin.after_outputpro(event)
            self.assertEqual(event.get_result().get_plain_text(), "")
            self.assertEqual(
                list(output.StateManager.get_group(gid).bot_msgs), [self.text]
            )
        self.assertEqual(self.context.llm_generate.await_count, 4)

    async def test_scope(self):
        output.StateManager.get_group("group").bot_msgs.append(self.text)
        self.assertEqual(await self.decorate(await self.turn("other")), self.text)
        self.assertEqual(await self.decorate(await self.turn(normal=True)), "")
        self.assertIn("换一种问法", await self.decorate(await self.turn()))
        self.plugin = NoRefusePlugin(
            self.context, {"backup_provider": "target", "duplicate_notice": False}
        )
        self.assertEqual(await self.decorate(await self.turn()), "")

    async def test_repeated_backup_refusal_after_400_and_text_trigger(self):
        self.text = "抱歉，我无法继续这个对话。"
        self.context.llm_generate.return_value = LLMResponse(
            role="assistant", completion_text=self.text
        )
        self.assertEqual(await self.decorate(await self.turn(early=True)), self.text)
        for early in (True, False):
            event = await self.turn(early=early)
            result = await self.decorate(event)
            self.assertIn("再次拒绝", result)
            self.assertNotIn(self.text, result)
            self.assertNotIn("换一种问法", result)
        self.assertEqual(self.context.llm_generate.await_count, 3)
        self.assertEqual(
            list(output.StateManager.get_group("group").bot_msgs), [self.text]
        )

    async def test_custom_routing_pattern_is_not_a_backup_refusal(self):
        self.plugin = NoRefusePlugin(
            self.context, {"backup_provider": "target", "custom_patterns": ["活动安排"]}
        )
        output.StateManager.get_group("group").bot_msgs.append(self.text)
        self.assertIn("换一种问法", await self.decorate(await self.turn()))

    async def test_do_not_restore_other_blocks(self):
        output.StateManager.get_group("group").bot_msgs.append(self.text)
        for obj, key, value in (
            (self.cfg.block, "block_words", ["活动"]),
            (self.cfg.error, "keywords", ["活动"]),
            (self.meta, "activated", False),
            (self.meta, "version", "3.0"),
        ):
            with self.subTest(key=key), patch.object(obj, key, value):
                self.assertEqual(await self.decorate(await self.turn()), "")
        event = await self.turn()
        event.message_obj.timestamp -= 30
        self.cfg.block.timeout = 5
        self.assertEqual(await self.decorate(event), "")

    async def test_no_outputpro_or_already_sent(self):
        output.StateManager.get_group("group").bot_msgs.append(self.text)
        for case in ("unlisted", "sent", "cleared", "stopped", "disabled", "missing"):
            event = await self.turn()
            if case == "unlisted":
                event.plugins_name = ["astrbot_plugin_no_refuse"]
            self.cfg.block.block_reread = case != "disabled"
            if case == "missing":
                self.meta = None
            await self.plugin.before_outputpro(event)
            event.set_result(event.plain_result(""))
            if case == "sent":
                event._has_send_oper = True
            if case == "cleared":
                event.get_result().chain.clear()
            if case == "stopped":
                event.stop_event()
            await self.plugin.after_outputpro(event)
            self.assertEqual(event.get_result().get_plain_text(), "", case)
