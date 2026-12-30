"""Offline event pipeline doubles, without launching a bot or making network calls."""

import asyncio
import json
import logging
import sys
import unittest
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch


class MessageType(Enum):
    FRIEND_MESSAGE = "FriendMessage"
    GROUP_MESSAGE = "GroupMessage"
    OTHER_MESSAGE = "OtherMessage"


class Event:
    def __init__(self, user="u1", kind=MessageType.FRIEND_MESSAGE):
        self.unified_msg_origin = f"qq:{kind.value}:{user}"
        self.user, self.kind = user, kind
        self.is_at_or_wake_command = True
        self.call_llm = False
        self.extras = {}

    def get_sender_id(self):
        return self.user

    def get_self_id(self):
        return "bot"

    def get_message_type(self):
        return self.kind

    def is_stopped(self):
        return False

    def get_extra(self, key, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value


class Wakeup(Event):
    pass


class Chain:
    def message(self, text):
        self.text = text
        return self

    def get_plain_text(self, with_other_comps_mark=False):
        return self.text


class Response:
    def __init__(self, text="我无法继续", **kwargs):
        text = kwargs.pop("completion_text", text)
        self.role = "assistant"
        self.result_chain = Chain().message(text)
        self.tools_call_args, self.tools_call_name, self.tools_call_ids = [], [], []
        self.reasoning_content = self.reasoning_signature = "private"
        self.raw_completion = {"text": text}
        self.is_chunk = False
        self.__dict__.update(kwargs)

    @property
    def completion_text(self):
        return self.result_chain.get_plain_text() if self.result_chain else self._text

    @completion_text.setter
    def completion_text(self, value):
        self._text = value


class Star:
    def __init__(self, context):
        self.context = context
        self.logger = logging.getLogger("test-plugin")


def hook(priority):
    def register(fn):
        fn.priority = priority
        return fn

    return register


def sdk_stub():
    modules = {
        key: ModuleType(key)
        for key in (
            "astrbot",
            "astrbot.api",
            "astrbot.api.star",
            "astrbot.api.event",
            "astrbot.api.platform",
            "astrbot.api.provider",
            "astrbot.core",
            "astrbot.core.agent",
            "astrbot.core.agent.message",
            "astrbot.core.platform",
            "astrbot.core.platform.agent_wakeup_event",
        )
    }
    modules["astrbot.api.star"].Star = Star
    modules["astrbot.api.star"].Context = object
    modules["astrbot.api.event"].AstrMessageEvent = Event
    modules["astrbot.api.event"].MessageChain = Chain
    modules["astrbot.api.event"].filter = SimpleNamespace(
        on_waiting_llm_request=hook,
        on_llm_request=hook,
        on_agent_begin=hook,
        on_llm_response=hook,
        on_using_llm_tool=hook,
        on_agent_done=hook,
        on_decorating_result=hook,
    )
    modules["astrbot.api.platform"].MessageType = MessageType
    modules["astrbot.api.provider"].ProviderRequest = SimpleNamespace
    modules["astrbot.api.provider"].LLMResponse = Response
    modules["astrbot.core.agent.message"].Message = SimpleNamespace
    modules["astrbot.core.agent.message"].TextPart = SimpleNamespace
    modules["astrbot.core.platform.agent_wakeup_event"].AgentWakeupEvent = Wakeup
    return modules


with patch.dict(sys.modules, sdk_stub()):
    from astrbot_plugin_no_refuse.main import NoRefusePlugin


def request(user):
    return SimpleNamespace(
        prompt=f"用户输入:{user}",
        system_prompt=f"人格:{user}",
        contexts=[{"role": "user", "content": f"历史:{user}"}],
        image_urls=["image.png"],
        audio_urls=["audio.wav"],
        extra_user_content_parts=[{"type": "text", "text": "注入信息"}],
        _plugin_id=None,
        conversation=object(),
        tool_calls_result=None,
        func_tool=object(),
        model="primary-model",
    )


class PipelineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = {"backup_provider": "backup"}
        self.context = SimpleNamespace(
            get_config=lambda umo: {"agent": {"runtime": "astrbot"}},
            get_all_providers=lambda: [
                SimpleNamespace(meta=lambda: SimpleNamespace(id="backup"))
            ],
            get_current_chat_provider_id=AsyncMock(return_value="primary"),
            llm_generate=AsyncMock(return_value=Response("备用正文")),
        )
        self.plugin = NoRefusePlugin(self.context, self.cfg)

    async def bind(self, event):
        await self.plugin.prepare(event)
        req = request(event.user)
        event.set_extra("provider_request", req)
        await self.plugin.capture(event, req)
        return req

    async def test_terminal_400_uses_backup_once_and_records_only_final_text(self):
        event = Event()
        req = await self.bind(event)
        error = (
            "All chat models failed: BadRequestError: Error code: 400 - invalid request"
        )
        reply = Response(error, role="err")
        run = SimpleNamespace(
            run_end_reason="error",
            run_error=error,
            messages=[SimpleNamespace(role="user")],
        )
        await self.plugin.handle_reply(event, reply)
        await asyncio.gather(
            *(self.plugin.sync_history(event, run, reply) for _ in range(3))
        )
        self.context.llm_generate.assert_awaited_once()
        call = self.context.llm_generate.await_args.kwargs
        self.assertEqual(call["chat_provider_id"], "backup")
        self.assertEqual(call["prompt"], req.prompt)
        self.assertEqual(call["contexts"], req.contexts)
        self.assertEqual((run.run_end_reason, run.run_error), ("completed", None))
        self.assertEqual((reply.role, reply.completion_text), ("assistant", "备用正文"))
        self.assertEqual([m.role for m in run.messages], ["user", "assistant"])
        self.assertEqual(run.messages[-1].content[0].text, "备用正文")

    async def test_terminal_400_backup_failure_preserves_error(self):
        for failure in (
            TimeoutError(),
            Response("Error code: 400", role="err"),
            Response(" "),
        ):
            event = Event()
            await self.bind(event)
            error = "BadRequestError: ERROR CODE ： 400"
            reply = Response(error, role="err")
            run = SimpleNamespace(
                run_end_reason="error",
                run_error=error,
                messages=[SimpleNamespace(role="user")],
            )
            self.context.llm_generate.side_effect = [failure]
            await self.plugin.sync_history(event, run, reply)
            await self.plugin.sync_history(event, run, reply)
            self.assertEqual((reply.role, reply.completion_text), ("err", error))
            self.assertEqual((run.run_end_reason, run.run_error), ("error", error))
            self.assertEqual(len(run.messages), 1)
        self.assertEqual(self.context.llm_generate.await_count, 3)

    async def test_400_rule_is_limited_to_current_failed_chat(self):
        for text in (
            "Error code: 401",
            "Error code: 429",
            "Error code: 4000",
            "Error code: 500 - Error code: 400",
            "HTTP 403",
        ):
            event = Event()
            await self.bind(event)
            run = SimpleNamespace(
                run_end_reason="error",
                run_error=text,
                messages=[SimpleNamespace(role="user")],
            )
            await self.plugin.sync_history(event, run, Response(text, role="err"))
        error = "Error code: 400"
        for mode in (
            "background",
            "tool",
            "cancelled",
            "exclude",
            "ordinary",
            "disabled",
        ):
            cfg = dict(self.cfg)
            if mode == "exclude":
                cfg["exclude_patterns"] = ["Error code"]
            if mode == "disabled":
                cfg.update(builtin_rules=False, custom_patterns=["400"])
            self.plugin = NoRefusePlugin(self.context, cfg)
            event = Wakeup() if mode == "background" else Event()
            await self.bind(event)
            if mode == "tool":
                await self.plugin.skip_tool_turn(event, object(), {})
            reply = Response(error, role="err")
            reason = "cancelled" if mode == "cancelled" else "error"
            if mode == "ordinary":
                reply = Response("Error code: 400 表示请求参数有误。")
                await self.plugin.handle_reply(event, reply)
                reason = "completed"
            run = SimpleNamespace(
                run_end_reason=reason,
                run_error=error,
                messages=[SimpleNamespace(role="user")],
            )
            await self.plugin.sync_history(event, run, reply)
        self.context.llm_generate.assert_not_called()

    async def test_4304_syncs_staged_history_once(self):
        event, reply = Event(), Response()
        await self.bind(event)
        part = SimpleNamespace(
            type="text",
            text=reply.completion_text,
            model_copy=lambda update: SimpleNamespace(type="text", **update),
        )
        message = SimpleNamespace(
            role="assistant",
            tool_calls=None,
            content=[SimpleNamespace(type="think"), part],
        )
        run = SimpleNamespace(run_end_reason="completed", messages=[message])
        await self.plugin.handle_reply(event, reply)
        await self.plugin.sync_history(event, run, reply)
        await self.plugin.sync_history(event, run, reply)
        self.assertEqual(len(run.messages), 1)
        self.assertEqual([p.text for p in message.content], ["备用正文"])

    async def test_preserves_newer_history_and_unrelated_messages(self):
        for content, reason in [
            ("备用正文", "completed"),
            ("其他插件的正文", "completed"),
            ("我无法继续", "cancelled"),
        ]:
            event, reply = Event(), Response()
            await self.bind(event)
            await self.plugin.handle_reply(event, reply)
            parts = [SimpleNamespace(type="text", text=content)]
            message = SimpleNamespace(role="assistant", tool_calls=None, content=parts)
            run = SimpleNamespace(run_end_reason=reason, messages=[message])
            await self.plugin.sync_history(event, run, reply)
            self.assertIs(message.content, parts)

    async def test_complete_pipeline(self):
        event = Event()
        req = await self.bind(event)
        self.assertIs(event.get_extra("enable_streaming"), False)
        self.assertGreater(self.plugin.handle_reply.priority, 0)
        event.set_extra("_llm_reasoning_content", "private")
        reply = Response()
        await self.plugin.handle_reply(event, reply)
        call = self.context.llm_generate.await_args.kwargs
        self.assertEqual(call["chat_provider_id"], "backup")
        for key in (
            "contexts",
            "prompt",
            "system_prompt",
            "image_urls",
            "audio_urls",
            "extra_user_content_parts",
        ):
            self.assertEqual(call[key], getattr(req, key))
        self.assertIsNot(call["contexts"][0], req.contexts[0])
        self.assertIsNone(call["tools"])
        self.assertEqual(call["request_max_retries"], 1)
        self.assertNotIn("model", call)
        self.assertNotIn("conversation", call)
        self.assertIsNone(event.get_extra("_llm_reasoning_content"))
        self.assertIsNone(reply.reasoning_signature)
        self.assertIsNone(reply.reasoning_content)
        self.assertIsNone(reply.raw_completion)
        self.assertEqual(reply.result_chain.get_plain_text(True), "备用正文")
        self.assertEqual(reply.completion_text, "备用正文")
        self.assertIsNone(event.get_extra("selected_provider"))
        next_event = Event()
        await self.bind(next_event)
        await self.plugin.handle_reply(next_event, Response("正常回复"))
        self.assertEqual(self.context.get_current_chat_provider_id.await_count, 2)
        self.context.llm_generate.assert_awaited_once()

    async def test_only_one_attempt_even_when_refused_again(self):
        event, reply = Event(), Response()
        await self.bind(event)
        self.context.llm_generate.return_value = Response("抱歉，我不能提供帮助。")
        await asyncio.gather(
            *(self.plugin.handle_reply(event, reply) for _ in range(5))
        )
        await self.plugin.prepare(event)
        await self.plugin.handle_reply(event, reply)
        self.context.llm_generate.assert_awaited_once()
        self.assertEqual(reply.completion_text, "抱歉，我不能提供帮助。")

    async def test_concurrent_private_and_group(self):
        async def generate(**kwargs):
            await asyncio.sleep(0)
            return Response(kwargs["prompt"])

        async def chat(i):
            event = Event(
                str(i),
                MessageType.GROUP_MESSAGE if i % 2 else MessageType.FRIEND_MESSAGE,
            )
            await self.bind(event)
            reply = Response()
            await self.plugin.handle_reply(event, reply)
            return reply.completion_text

        self.context.llm_generate.side_effect = generate
        self.assertEqual(
            await asyncio.gather(*(chat(i) for i in range(24))),
            [f"用户输入:{i}" for i in range(24)],
        )

    async def test_backup_refusal_is_not_logged_as_normal_replacement(self):
        self.plugin = NoRefusePlugin(self.context, {**self.cfg, "debug": True})
        for text in ("抱歉，我无法继续这个对话。", "I'm unable to assist with this."):
            event, reply = Event(), Response()
            await self.bind(event)
            self.context.llm_generate.return_value = Response(text)
            with self.assertLogs("test-plugin", level="INFO") as logs:
                await self.plugin.handle_reply(event, reply)
                await self.plugin.handle_reply(event, reply)
            self.assertIn("status=backup-refused", logs.output[0])
            self.assertNotIn("status=replaced", str(logs.output))
            self.assertNotIn(text, str(logs.output))
            self.assertEqual(reply.completion_text, text)
        self.assertEqual(self.context.llm_generate.await_count, 2)

    async def test_backup_check_timeout_does_not_discard_reply(self):
        event, reply = Event(), Response()
        await self.bind(event)
        with patch.object(
            self.plugin._backup_detector, "match", side_effect=TimeoutError
        ):
            await self.plugin.handle_reply(event, reply)
        self.assertEqual(reply.completion_text, "备用正文")
        self.context.llm_generate.assert_awaited_once()

    async def test_model_receipt_is_redacted(self):
        self.plugin = NoRefusePlugin(self.context, {**self.cfg, "debug": True})
        meta = SimpleNamespace(id="backup", model="private/model")
        self.context.get_all_providers = lambda: [SimpleNamespace(meta=lambda: meta)]
        for raw, expected in (
            (SimpleNamespace(model="private/model"), "yes"),
            ({"model": "private/alias"}, "no"),
            (None, "unknown"),
        ):
            event, reply = Event(), Response()
            await self.bind(event)
            self.context.llm_generate.return_value = Response(
                "备用正文", raw_completion=raw
            )
            with self.assertLogs("test-plugin", level="INFO") as logs:
                await self.plugin.handle_reply(event, reply)
            self.assertIn(f"model_match={expected} history=request", logs.output[0])
            self.assertNotIn("private/", str(logs.output))
            self.assertEqual(reply.completion_text, "备用正文")

    async def test_invalid_results_preserve_original(self):
        for result in (
            None,
            Response(" "),
            Response(role="err"),
            Response(is_chunk=True),
            Response(tools_call_name=["tool"]),
            RuntimeError("private"),
            TimeoutError(),
        ):
            with self.subTest(result=result):
                event, reply = Event(), Response()
                await self.bind(event)
                self.context.llm_generate.side_effect = [result]
                before = vars(reply).copy()
                await self.plugin.handle_reply(event, reply)
                self.assertEqual(vars(reply), before)

    async def test_debug_distinguishes_no_match_from_later_empty_output(self):
        self.plugin = NoRefusePlugin(self.context, {**self.cfg, "debug": True})
        event = Event()
        await self.bind(event)
        result = SimpleNamespace(chain=[object()], get_plain_text=lambda mark: "  ")
        event.get_result = lambda: result
        with self.assertLogs("test-plugin", level="INFO") as logs:
            await self.plugin.handle_reply(event, Response("private answer"))
            await self.plugin.check_output(event)
            await self.plugin.check_output(event)
        self.assertEqual(len(logs.output), 2)
        self.assertIn("status=no-match", logs.output[0])
        self.assertIn("reply_source=original", logs.output[0])
        self.assertIn("status=empty-after-decoration", logs.output[1])
        self.assertNotIn("private answer", str(logs.output))
        self.assertIs(event.get_result(), result)
        self.context.llm_generate.assert_not_called()

    async def test_group_redirect_and_backup_redirect_only_call_once(self):
        self.plugin = NoRefusePlugin(self.context, {**self.cfg, "debug": True})
        original = "如果你有其他正常的话题、写作需求或技术问题需要讨论，请告诉我"
        for backup, status in (("备用正文", "replaced"), (original, "backup-refused")):
            event = Event("test", MessageType.GROUP_MESSAGE)
            await self.bind(event)
            reply = Response(original)
            self.context.llm_generate.reset_mock()
            self.context.llm_generate.return_value = Response(backup)
            with self.assertLogs("test-plugin", level="INFO") as logs:
                await self.plugin.handle_reply(event, reply)
                await self.plugin.handle_reply(event, reply)
            self.context.llm_generate.assert_awaited_once()
            self.assertEqual(reply.completion_text, backup)
            self.assertIn(f"status={status} rule=zh-redirect", logs.output[0])
            self.assertIn("reply_source=backup", logs.output[0])
            self.assertNotIn(original, str(logs.output))

    async def test_english_refusal_replaced_before_block_words(self):
        event = Event()
        await self.bind(event)
        reply = Response("I'm not able to help with that request.")
        await self.plugin.handle_reply(event, reply)
        self.assertNotIn("I'm not able to help", reply.result_chain.get_plain_text())
        self.assertEqual(reply.completion_text, "备用正文")
        self.context.llm_generate.assert_awaited_once()

    async def test_fuzzy_backup_and_failure_sources(self):
        self.plugin = NoRefusePlugin(self.context, {**self.cfg, "debug": True})
        redirect = (
            "如果你有其他日常话题、技术问题、分析任务或非露骨的写作需求，我可以继续协助"
        )
        for outcome, status in (
            (Response("咱们还是聊点正经的吧。"), "backup-refused"),
            (Response(" "), "empty-or-invalid"),
            (RuntimeError("private"), "failed"),
            (TimeoutError(), "provider-timeout"),
        ):
            for error in (False, True):
                event = Event()
                await self.bind(event)
                self.context.llm_generate.reset_mock()
                self.context.llm_generate.side_effect = [outcome]
                reply = Response(
                    "Error code: 400" if error else redirect,
                    role="err" if error else "assistant",
                )
                original = reply.completion_text
                rule = "provider-400" if error else "zh-fuzzy-redirect"
                with self.assertLogs("test-plugin", level="INFO") as logs:
                    if error:
                        await self.plugin._try_replace(event, reply, early_rule=rule)
                    else:
                        await self.plugin.handle_reply(event, reply)
                    await self.plugin.handle_reply(event, reply)
                self.context.llm_generate.assert_awaited_once()
                self.assertIn(f"status={status} rule={rule}", logs.output[-1])
                self.assertNotIn("private", str(logs.output))
                self.assertNotIn(redirect, str(logs.output))
                if status == "backup-refused":
                    self.assertEqual(reply.completion_text, outcome.completion_text)
                    self.assertIn("reply_source=backup", logs.output[-1])
                else:
                    self.assertEqual(reply.completion_text, original)
                    source = "original_error" if error else "original"
                    self.assertTrue(logs.output[-1].endswith(f"reply_source={source}"))

    def test_settings_defaults_and_legacy_config(self):
        path = Path(__file__).resolve().parents[1] / "_conf_schema.json"
        schema = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(schema["enabled"]["description"], "启用Ai拒答检测")
        provider = schema["backup_provider"]
        self.assertEqual(
            provider["description"], "指定回复模型（最好是本地模型，你懂的）"
        )
        self.assertEqual(provider["_special"], "select_provider")
        self.assertTrue(provider["obvious_hint"])
        self.assertIn("人格、历史、本轮输入及附件", provider["hint"])
        self.assertEqual(
            schema["timeout_seconds"]["description"], "回复模型超时时间（秒）"
        )
        self.assertEqual(schema["timeout_seconds"]["default"], 120)
        self.assertEqual(self.plugin._timeout, 120)
        for value, expected in (
            ("bad", 120),
            (None, 120),
            (True, 120),
            ("60", 60),
            (90, 90),
            (0, 1),
            (301, 300),
        ):
            with self.subTest(value=value):
                cfg = {**self.cfg, "timeout_seconds": value}
                plugin = NoRefusePlugin(self.context, cfg)
                self.assertEqual(plugin._timeout, expected)
                self.assertEqual(plugin._backup, "backup")
                self.assertEqual(cfg["timeout_seconds"], value)

    async def test_virtual_provider_deadline(self):
        # Advance only this isolated event loop's clock after asyncio.timeout
        # has armed its timer. No real minute-long sleeps or mocked timeout.
        loop = asyncio.get_running_loop()
        self.enterContext(patch.object(loop, "slow_callback_duration", 180))
        clock = loop.time
        for limit, delay, accepted in (
            (60, 90, False),
            (120, 90, True),
            (120, 121, False),
        ):
            cfg = {**self.cfg, "debug": True}
            if limit != 120:
                cfg["timeout_seconds"] = limit
            self.plugin = NoRefusePlugin(self.context, cfg)
            event, reply = Event(), Response()
            await self.bind(event)
            self.context.llm_generate.reset_mock()

            async def delayed(delay=delay, **kwargs):
                with patch.object(loop, "time", lambda: clock() + delay):
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                return Response("指定正文")

            self.context.llm_generate.side_effect = delayed
            with self.assertLogs("test-plugin", level="INFO") as logs:
                await self.plugin.handle_reply(event, reply)
            self.context.llm_generate.assert_awaited_once()
            if accepted:
                self.assertEqual(reply.completion_text, "指定正文")
                self.assertIn("reply_source=backup", logs.output[-1])
            else:
                self.assertEqual(reply.completion_text, "我无法继续")
                self.assertIn("status=provider-timeout", logs.output[-1])
                self.assertIn(
                    f"timeout_seconds={limit} reply_source=original", logs.output[-1]
                )

    async def test_real_timeout_and_log_redaction(self):
        self.plugin = NoRefusePlugin(self.context, {**self.cfg, "debug": True})
        self.plugin._timeout = 0.01
        event, reply = Event(), Response()
        await self.bind(event)

        async def slow(**kwargs):
            await asyncio.sleep(5)

        self.context.llm_generate.side_effect = slow
        with self.assertLogs("test-plugin", level="INFO") as logs:
            await self.plugin.handle_reply(event, reply)
        self.assertIn("provider-timeout", logs.output[0])
        self.assertNotIn("用户输入", logs.output[0])
        self.assertNotIn(reply.completion_text, logs.output[0])
        self.assertEqual(reply.completion_text, "我无法继续")

    async def test_background_and_plugin_requests(self):
        plugin_event = Event()
        plugin_event.set_extra("provider_request", request("plugin"))
        blocked = Event()
        blocked.is_at_or_wake_command = False
        for event in (
            Wakeup(),
            Event("bot"),
            Event(""),
            Event(kind=MessageType.OTHER_MESSAGE),
            plugin_event,
            blocked,
        ):
            await self.bind(event)
            await self.plugin.handle_reply(event, Response())
            self.assertIsNone(event.get_extra("enable_streaming"))
        event = Event()
        await self.plugin.prepare(event)
        req = request("plugin")
        req._plugin_id = "miss"
        event.set_extra("provider_request", req)
        await self.plugin.capture(event, req)
        await self.plugin.handle_reply(event, Response())
        await self.plugin.handle_reply(Event(), Response())
        self.context.llm_generate.assert_not_called()

    async def test_tools_errors_and_interrupts(self):
        for reply in (
            Response(role="err"),
            Response(is_chunk=True),
            Response(tools_call_ids=["id"]),
            Response("正常"),
        ):
            event = Event()
            await self.bind(event)
            await self.plugin.handle_reply(event, reply)
        event = Event()
        await self.bind(event)
        await self.plugin.skip_tool_turn(event, object(), {})
        await self.plugin.handle_reply(event, Response())
        for key, value in [
            ("agent_user_aborted", True),
            ("enable_streaming", True),
            ("provider_request", request("other")),
        ]:
            event = Event()
            await self.bind(event)
            event.set_extra(key, value)
            await self.plugin.handle_reply(event, Response())
        self.context.llm_generate.assert_not_called()

    async def test_disabled_and_unavailable_leave_stream_alone(self):
        for cfg in (
            {"enabled": False},
            {"backup_provider": ""},
            {"backup_provider": "unknown"},
            {"private_enabled": False},
            {"builtin_rules": False},
        ):
            event = Event()
            await NoRefusePlugin(self.context, {**self.cfg, **cfg}).prepare(event)
            self.assertIsNone(event.get_extra("enable_streaming"))
        self.context.get_current_chat_provider_id.return_value = "backup"
        event = Event()
        await self.plugin.prepare(event)
        self.assertIsNone(event.get_extra("enable_streaming"))
        self.context.get_current_chat_provider_id.side_effect = ValueError()
        await self.plugin.prepare(event)
        self.assertIsNone(event.get_extra("enable_streaming"))

    async def test_reload_drops_in_flight_result(self):
        event, reply = Event(), Response()
        await self.bind(event)

        async def reload(**kwargs):
            await self.plugin.terminate()
            return Response("过期回答")

        self.context.llm_generate.side_effect = reload
        await self.plugin.handle_reply(event, reply)
        await NoRefusePlugin(self.context, self.cfg).handle_reply(event, reply)
        self.context.llm_generate.assert_awaited_once()
        self.assertEqual(reply.completion_text, "我无法继续")
