"""让Ai不再拒绝: one event, one optional alternate reply."""

import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Any

from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.platform import MessageType
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.agent.message import Message, TextPart
from astrbot.core.platform.agent_wakeup_event import AgentWakeupEvent

from .detector import RefusalDetector
from .fallback import assistant_text, generate_once, model_match, replace_text
from .output_guard import is_duplicate, is_empty_block
from .turn_router import bind_first_step

_DEFAULT_TIMEOUT_SECONDS = 120

_KEY = "astrbot_plugin_no_refuse.turn"


@dataclass(slots=True, repr=False)
class _Turn:
    owner: object
    expected_model: str | None = None
    compacted: list[Message] | None = None
    request: ProviderRequest | None = None
    finished: bool = False
    checked_text: bool = False
    replaced: tuple[LLMResponse, str] | None = None
    backup_text: str | None = None
    backup_refusal: str | None = None
    duplicate_pending: bool = False


def _interrupted(event: AstrMessageEvent) -> bool:
    return bool(
        event.is_stopped()
        or event.get_extra("agent_user_aborted")
        or event.get_extra("agent_stop_requested")
    )


class NoRefusePlugin(Star):
    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        cfg = config or {}
        self._owner = object()
        self._enabled = cfg.get("enabled", True) is True
        self._debug = cfg.get("debug", False) is True
        self._duplicate_notice = cfg.get("duplicate_notice", True) is True
        self._scope = {
            MessageType.FRIEND_MESSAGE: cfg.get("private_enabled", True) is True,
            MessageType.GROUP_MESSAGE: cfg.get("group_enabled", True) is True,
        }
        backup = cfg.get("backup_provider", "")
        self._backup = backup.strip() if isinstance(backup, str) else ""
        try:
            timeout = cfg.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
            if isinstance(timeout, bool):
                timeout = _DEFAULT_TIMEOUT_SECONDS
            self._timeout = max(1, min(300, int(timeout)))
        except (TypeError, ValueError, OverflowError):
            self._timeout = _DEFAULT_TIMEOUT_SECONDS
        self._detector = RefusalDetector(
            cfg.get("builtin_rules", True) is True,
            cfg.get("custom_patterns", []),
            cfg.get("exclude_patterns", []),
        )
        # A custom routing trigger (e.g. a test phrase) need not be a refusal.
        self._backup_detector = RefusalDetector(
            self._detector.builtin, [], cfg.get("exclude_patterns", [])
        )
        if self._detector.invalid:
            self.logger.warning(
                "无效正则配置：%s。请检查插件设置。", ", ".join(self._detector.invalid)
            )

    def _log(
        self, status: str, rule: str = "-", elapsed: float = 0, detail: str = ""
    ) -> None:
        if self._debug:
            self.logger.info(
                "拒答检测 status=%s rule=%s target=%r elapsed_ms=%.0f%s",
                status,
                rule,
                self._backup.split("/", 1)[0],
                elapsed * 1000,
                detail,
            )

    def _turn(self, event: AstrMessageEvent) -> _Turn | None:
        state = event.get_extra(_KEY)
        if (
            self._enabled
            and isinstance(state, _Turn)
            and state.owner is self._owner
            and not state.finished
        ):
            return state
        return None

    @filter.on_waiting_llm_request(priority=-10000)
    async def prepare(self, event: AstrMessageEvent) -> None:
        """Only opt in the default platform chat path, after other routing hooks."""
        if (
            not self._enabled
            or not self._backup
            or not self._detector.active
            or isinstance(event, AgentWakeupEvent)
            or not self._scope.get(event.get_message_type(), False)
            or not event.is_at_or_wake_command
            or event.call_llm
            or event.get_extra("provider_request") is not None
            or event.get_extra(_KEY) is not None
            or event.get_extra("action_type") == "live"
            or not event.get_sender_id()
            or event.get_sender_id() == event.get_self_id()
            or _interrupted(event)
        ):
            return
        try:
            umo = event.unified_msg_origin
            if (
                self.context.get_config(umo).get("agent", {}).get("runtime", "astrbot")
                != "astrbot"
            ):
                return
            providers = (p.meta() for p in self.context.get_all_providers())
            target = next((p for p in providers if p.id == self._backup), None)
            if target is None:
                self._log("unavailable")
                return
            primary = event.get_extra(
                "selected_provider"
            ) or await self.context.get_current_chat_provider_id(umo)
            if not primary or primary == self._backup:
                self._log("same-or-unknown-provider")
                return
        except Exception:  # noqa: BLE001 - provider adapters have no common error type
            self._log("provider-lookup-failed")
            return
        if self._enabled and not _interrupted(event):
            event.set_extra(
                _KEY, _Turn(self._owner, expected_model=getattr(target, "model", None))
            )
            event.set_extra("enable_streaming", False)

    @filter.on_llm_request(priority=-10000)
    async def capture(self, event: AstrMessageEvent, request: ProviderRequest) -> None:
        """Bind the request that the native main session attached to this event."""
        state = self._turn(event)
        if not state:
            return
        if (
            state.request is not None
            or event.get_extra("provider_request") is not request
            or request._plugin_id
            or request.conversation is None
            or request.tool_calls_result
            or not (
                request.prompt
                or request.image_urls
                or request.audio_urls
                or request.extra_user_content_parts
            )
        ):
            state.finished = True
            return
        state.request = request

    @filter.on_agent_begin(priority=-10000)
    async def bind_router(self, event: AstrMessageEvent, run_context: Any) -> None:
        state = self._turn(event)
        if not state or not state.request or not self._detector.builtin:
            return

        async def route(runner, reply, exc):
            if (
                self._turn(event) is not state
                or _interrupted(event)
                or runner.req is not state.request
                or event.get_extra("provider_request") is not runner.req
                or event.get_extra("enable_streaming") is not False
                or runner.req._plugin_id
                or runner.req.tool_calls_result
                or runner.provider.provider_config.get("id") == self._backup
                or not run_context.messages
                or run_context.messages[-1].role != "user"
                or runner._is_stop_requested()
            ):
                return None
            if exc is not None:
                code = getattr(exc, "status_code", None)
                if code is not None and str(code) != "400":
                    return None
                detail = str(exc)
                if code is not None and not detail.lower().startswith(
                    "error code: 400"
                ):
                    detail = f"Error code: 400 - {detail}"
                reply = LLMResponse(role="err", completion_text=detail)
            try:
                rule = await asyncio.to_thread(
                    self._detector.match, reply.completion_text, provider_error=True
                )
            except TimeoutError:
                self._log("rule-timeout", detail=" reply_source=original_error")
                return None
            if (
                not rule
                or self._turn(event) is not state
                or runner._is_stop_requested()
                or _interrupted(event)
            ):
                return None
            self._log("first-400", rule)
            await self._try_replace(event, reply, early_rule=rule)
            return reply if state.finished else None

        def on_compacted(history: list[Message]) -> None:
            state.compacted = history

        try:
            bound = bind_first_step(
                event, run_context, state.request, route, on_compacted
            )
        except (AttributeError, TypeError):
            bound = False
        self._log("router-ready" if bound else "terminal-only")

    @filter.on_using_llm_tool(priority=10000)
    async def skip_tool_turn(
        self, event: AstrMessageEvent, tool: Any, tool_args: dict | None
    ) -> None:
        """Never replay a turn that has already executed a tool or delegation."""
        if state := self._turn(event):
            state.finished = True
            state.request = None

    @filter.on_llm_response(priority=10000)
    async def handle_reply(
        self, event: AstrMessageEvent, response: LLMResponse
    ) -> None:
        if response.role == "assistant":
            await self._try_replace(event, response)

    async def _try_replace(
        self,
        event: AstrMessageEvent,
        response: LLMResponse,
        failed_run: Any = None,
        *,
        early_rule: str | None = None,
    ) -> None:
        state = self._turn(event)
        if not state or state.request is None or response.is_chunk:
            return
        # Claim synchronously, before any await, including matching in a worker.
        state.finished = True
        request, state.request = state.request, None
        if (
            _interrupted(event)
            or event.get_extra("enable_streaming") is not False
            or event.get_extra("provider_request") is not request
            or event.get_extra("selected_provider") == self._backup
            or request._plugin_id
            or request.tool_calls_result
        ):
            return
        rule = early_rule
        start = monotonic()
        retained = (
            " reply_source=original_error"
            if response.role == "err"
            else " reply_source=original"
        )
        try:
            original = (
                response.completion_text
                if failed_run is not None or early_rule
                else assistant_text(response)
            )
            if not original:
                self._log("no-plain-reply", detail=retained)
                return
            state.checked_text = True
            rule = rule or await asyncio.to_thread(
                self._detector.match, original, provider_error=failed_run is not None
            )
            if not rule:
                self._log("no-match", elapsed=monotonic() - start, detail=retained)
                return
            if not self._enabled or _interrupted(event):
                return
            backup = await generate_once(
                self.context, self._backup, request, self._timeout, state.compacted
            )
            text = assistant_text(backup)
            if not text:
                self._log("empty-or-invalid", rule, monotonic() - start, retained)
                return
            if self._backup_detector.active and (self._debug or self._duplicate_notice):
                try:
                    state.backup_refusal = await asyncio.to_thread(
                        self._backup_detector.match, text
                    )
                except TimeoutError:
                    # Diagnostics must never discard a valid provider response.
                    self._log("backup-check-timeout", rule, monotonic() - start)
            if (
                not self._enabled
                or _interrupted(event)
                or response.completion_text != original
            ):
                return
            if early_rule:
                # Native processing will record this reply and run normal hooks.
                replace_text(response, text)
                response.role = "assistant"
            elif failed_run is None:
                replace_text(response, text)
                state.replaced = (response, original)
            else:
                # The native error path has no assistant message. AstrBot builds
                # the turn result and commits this working history after the hook.
                message = Message(role="assistant", content=[TextPart(text=text)])
                replace_text(response, text)
                response.role = "assistant"
                failed_run.messages.append(message)
                failed_run.run_error = None
                failed_run.run_end_reason = "completed"
            event.set_extra("_llm_reasoning_content", None)
            if self._duplicate_notice:
                state.backup_text = text
            detail = ""
            if self._debug:
                source = "compacted" if state.compacted is not None else "request"
                detail = (
                    f" model_match={model_match(backup, state.expected_model)}"
                    f" history={source} reply_source=backup"
                )
            self._log(
                "backup-refused" if state.backup_refusal else "replaced",
                rule,
                monotonic() - start,
                detail,
            )
        except TimeoutError:
            limit = f" timeout_seconds={self._timeout}" if rule else ""
            self._log(
                "provider-timeout" if rule else "rule-timeout",
                rule or "-",
                monotonic() - start,
                limit + retained,
            )
        except Exception:  # noqa: BLE001 - retain the original reply on any adapter error
            # Provider exceptions may contain authorization headers or user text.
            self._log("failed", rule or "-", monotonic() - start, retained)

    @filter.on_agent_done(priority=10000)
    async def sync_history(
        self, event: AstrMessageEvent, run_context: Any, response: LLMResponse | None
    ) -> None:
        """Recover terminal provider errors, or sync a reply staged early by 4.30.4."""
        if (
            response is not None
            and response.role == "err"
            and run_context.run_end_reason == "error"
            and run_context.messages
            and run_context.messages[-1].role == "user"
        ):
            await self._try_replace(event, response, failed_run=run_context)
            return
        state = event.get_extra(_KEY)
        if (
            not isinstance(state, _Turn)
            or state.owner is not self._owner
            or not state.replaced
        ):
            return
        replaced, original = state.replaced
        if response is not replaced:
            return
        state.replaced = None
        if (
            not self._enabled
            or _interrupted(event)
            or run_context.run_end_reason != "completed"
            or not run_context.messages
        ):
            return
        last = run_context.messages[-1]
        if (
            last.role != "assistant"
            or last.tool_calls
            or not isinstance(last.content, list)
        ):
            return
        parts = last.content
        if [part.type for part in parts] not in (["text"], ["think", "text"]):
            return
        text = assistant_text(response)
        if text and parts[-1].text == original:
            last.content = [parts[-1].model_copy(update={"text": text})]

    @filter.on_decorating_result(priority=16)
    async def before_outputpro(self, event: AstrMessageEvent) -> None:
        state = event.get_extra(_KEY)
        if (
            not self._enabled
            or not isinstance(state, _Turn)
            or state.owner is not self._owner
            or not state.backup_text
        ):
            return
        text, state.backup_text = state.backup_text, None
        if not _interrupted(event):
            state.duplicate_pending = is_duplicate(self.context, event, text, __name__)

    @filter.on_decorating_result(priority=14)
    async def after_outputpro(self, event: AstrMessageEvent) -> None:
        state = event.get_extra(_KEY)
        if (
            not self._enabled
            or not isinstance(state, _Turn)
            or state.owner is not self._owner
            or not state.duplicate_pending
        ):
            return
        state.duplicate_pending = False
        if not _interrupted(event) and is_empty_block(event):
            if state.backup_refusal:
                event.set_result(
                    event.plain_result("模型再次拒绝了这个请求，未生成新的回答。")
                )
                self._log("duplicate-refusal-notice", state.backup_refusal)
                return
            event.set_result(event.plain_result("这次的回复与之前重复，请换一种问法。"))
            self._log("duplicate-notice")

    @filter.on_decorating_result(priority=-10000)
    async def check_output(self, event: AstrMessageEvent) -> None:
        """Observe only: a splitter may already have sent and cleared the result."""
        if not self._enabled or not self._debug:
            return
        state = event.get_extra(_KEY)
        if (
            not isinstance(state, _Turn)
            or state.owner is not self._owner
            or not state.checked_text
        ):
            return
        state.checked_text = False
        result = event.get_result()
        if not result or not result.chain or not result.get_plain_text(True).strip():
            self._log("empty-after-decoration")

    async def terminate(self) -> None:
        self._enabled = False
