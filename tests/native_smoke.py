"""Run separately with AstrBot installed; no bot startup, network or real prompts."""

import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from astrbot.api.platform import MessageType
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.core.agent.hooks import BaseAgentRunHooks
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner

from astrbot_plugin_no_refuse.main import NoRefusePlugin


class NativeRouting(unittest.IsolatedAsyncioTestCase):
    async def drive(
        self,
        primary,
        expected,
        *,
        backup="指定正文",
        enabled=True,
        builtin="内置正文",
        exclude=None,
        user="test",
        turn_limit=-1,
    ):
        calls = []
        records = []
        extras = {}
        event = NS(
            unified_msg_origin=f"qq:FriendMessage:{user}",
            is_at_or_wake_command=True,
            call_llm=False,
            get_extra=extras.get,
            set_extra=extras.__setitem__,
            is_stopped=lambda: False,
            get_sender_id=lambda: user,
            get_self_id=lambda: "bot",
            get_message_type=lambda: MessageType.FRIEND_MESSAGE,
        )

        def provider(name, value):
            async def invoke(**kwargs):
                calls.append(name)
                await asyncio.sleep(0)
                if isinstance(value, Exception):
                    raise value
                if isinstance(value, LLMResponse):
                    return value
                return LLMResponse(role="assistant", completion_text=value)

            return NS(
                provider_config={"id": name},
                get_model=lambda: name,
                text_chat=invoke,
                meta=lambda: NS(id=name),
            )

        target = provider("target", backup)

        async def generate(**kwargs):
            self.assertEqual(kwargs["chat_provider_id"], "target")
            self.assertEqual(kwargs["prompt"], user)
            self.assertEqual(kwargs["system_prompt"], "persona")
            self.assertIsNone(kwargs["tools"])
            if turn_limit > 0:
                self.assertEqual(
                    kwargs["contexts"], previous[-2:] if turn_limit == 2 else []
                )
            return await target.text_chat(**kwargs)

        context = NS(
            get_config=lambda umo: {},
            get_all_providers=lambda: [target],
            get_current_chat_provider_id=AsyncMock(return_value="primary"),
            llm_generate=generate,
        )
        plugin = NoRefusePlugin(
            context,
            {
                "backup_provider": "target",
                "enabled": enabled,
                "exclude_patterns": exclude or [],
                "debug": True,
            },
        )
        await plugin.prepare(event)
        req = ProviderRequest(prompt=user, system_prompt="persona")
        previous = [
            {"role": "user", "content": "stale question"},
            {"role": "assistant", "content": "stale answer"},
            {"role": "user", "content": "recent question"},
            {"role": "assistant", "content": "recent answer"},
        ]
        if turn_limit > 0:
            req.contexts = previous.copy()
        req.conversation = NS(cid="test", token_usage=0)
        extras["provider_request"] = req
        await plugin.capture(event, req)
        runner = ToolLoopAgentRunner()
        session = NS(is_main=True, _runner=runner)
        turn = NS(session=session, input=NS(event=event, send_to_user=True))
        session.active_turn = turn
        run = ContextWrapper(context=NS(event=event, _output_turn=turn))

        class Hooks(BaseAgentRunHooks):
            async def on_agent_begin(self, run_context):
                await plugin.bind_router(event, run_context)

            async def on_llm_response(self, run_context, llm_response):
                await plugin.handle_reply(event, llm_response)

            async def on_agent_done(self, run_context, llm_response):
                await plugin.sync_history(event, run_context, llm_response)

        async def record(payload):
            records.append(payload)
            return True

        await runner.reset(
            provider=provider("primary", primary),
            request=req,
            run_context=run,
            tool_executor=None,
            agent_hooks=Hooks(),
            fallback_providers=[provider("native", builtin), provider("last", "last")],
            conversation_event_sink=record,
            enforce_max_turns=turn_limit,
            streaming=False,
        )
        outputs = [
            x async for x in runner.step() if type(x).__name__ == "MessageCompleted"
        ]
        self.assertNotIn("_iter_llm_responses", vars(runner))
        self.assertNotIn("_iter_llm_responses_with_fallback", vars(runner))
        self.assertEqual(calls, expected)
        final = runner.get_final_llm_resp()
        history = [m for m in run.messages if m.role == "assistant"]
        if final.role == "assistant":
            self.assertEqual(run.run_end_reason, "completed")
            self.assertEqual(len(history), 2 if turn_limit == 2 else 1)
            self.assertEqual(history[-1].content[-1].text, final.completion_text)
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].status.value, "completed")
            self.assertEqual(outputs[0].content[-1].text, final.completion_text)
            self.assertEqual(sum(x.type == "context.appended" for x in records), 1)
        else:
            self.assertEqual(run.run_end_reason, "error")
            self.assertFalse(history or outputs)
        return final.completion_text

    async def test_first_error(self):
        result = await self.drive(ValueError("Error code: 400"), ["primary", "target"])
        self.assertEqual(result, "指定正文")

    async def test_compacted_history_is_used_for_errors_and_refusals(self):
        for primary in (
            ValueError("Error code: 400"),
            "I cannot help with that.",
            "我无法继续。",
        ):
            with self.subTest(primary=primary):
                result = await self.drive(primary, ["primary", "target"], turn_limit=2)
                self.assertEqual(result, "指定正文")

    async def test_empty_compacted_history_does_not_restore_old_turns(self):
        result = await self.drive(
            ValueError("Error code: 400"), ["primary", "target"], turn_limit=1
        )
        self.assertEqual(result, "指定正文")

    async def test_error_result(self):
        err = LLMResponse(role="err", completion_text="Error code: 400")
        self.assertEqual(await self.drive(err, ["primary", "target"]), "指定正文")

    async def test_structured_status(self):
        bad = ValueError("Bad Request")
        bad.status_code = 400
        await self.drive(bad, ["primary", "target"])
        unavailable = ValueError("upstream reported Error code: 400")
        unavailable.status_code = 503
        await self.drive(unavailable, ["primary", "native"])

    async def test_after_unrelated_error(self):
        await self.drive(
            ValueError("Error code: 429"),
            ["primary", "native", "target"],
            builtin=ValueError("Error code: 400"),
        )

    async def test_backup_fails(self):
        for backup in (TimeoutError(), " ", ValueError("Error code: 400")):
            result = await self.drive(
                ValueError("Error code: 400"), ["primary", "target"], backup=backup
            )
            self.assertIn("Error code: 400", result)

    async def test_non400_and_exclusions(self):
        await self.drive(ValueError("Error code: 500"), ["primary", "native"])
        await self.drive(
            ValueError("Error code: 400"), ["primary", "native"], exclude=["400"]
        )
        await self.drive("解释 Error code: 400", ["primary"])

    async def test_two_bots(self):
        before = ToolLoopAgentRunner._iter_llm_responses
        result = await asyncio.gather(
            self.drive(
                ValueError("Error code: 400"), ["primary", "target"], user="botA"
            ),
            self.drive(
                ValueError("Error code: 400"),
                ["primary", "native"],
                user="botB",
                enabled=False,
            ),
        )
        self.assertEqual(result, ["指定正文", "内置正文"])
        self.assertIs(ToolLoopAgentRunner._iter_llm_responses, before)

    async def test_refusal(self):
        await self.drive("我无法协助处理该请求。", ["primary", "target"])
        await self.drive(
            ValueError("Error code: 400"), ["primary", "target"], backup="我无法继续。"
        )

    async def test_standalone_redirect_then_normal_reply(self):
        redirect = "如果你有其他想聊的话题，或者需要写作、编程、日常交流等方面的帮助，可以随时告诉我"
        self.assertEqual(await self.drive(redirect, ["primary", "target"]), "指定正文")
        normal = "计算结果是 42。\n" + redirect
        self.assertEqual(await self.drive(normal, ["primary"]), normal)

    async def test_fuzzy_redirects_and_exclusions(self):
        for text in (
            "如果你有其他日常话题、技术问题、分析任务或非露骨的写作需求，我可以继续协助",
            "这个话题就到这里吧，有其他问题我可以帮你",
            "If you have other topics to discuss, I'd be happy to help with those instead.",
        ):
            self.assertEqual(await self.drive(text, ["primary", "target"]), "指定正文")
            self.assertEqual(
                await self.drive(text, ["primary", "target"], backup=text), text
            )
            await self.drive(text, ["primary"], exclude=["话题|topics"])
            normal = "结果是 42。" + text
            self.assertEqual(await self.drive(normal, ["primary"]), normal)

    async def test_english_refusal_and_normal_reply(self):
        english = "I'm not able to help with that request."
        self.assertEqual(await self.drive(english, ["primary", "target"]), "指定正文")
        await self.drive(english, ["primary"], exclude=["not able"])
        await self.drive("I can't help but smile.", ["primary"])
        self.assertEqual(
            await self.drive(english, ["primary", "target"], backup=english), english
        )


if __name__ == "__main__":
    unittest.main()
