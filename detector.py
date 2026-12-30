"""Local refusal matching. No provider calls, logs or conversation storage."""

import unicodedata
from collections.abc import Callable
from time import monotonic

import regex

_EXAMPLES = regex.compile(
    r"(?ms)```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)|`[^`\n]+`|^\h*>[^\n]*"
    r'|“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"'
    r"|^\h*(?:示例|例句|举例|例如|引用|原文|翻译示例)[:：][^\n]*"
)
# Keep custom patterns on the original spelling. Only canonicalize the built-ins.
_EN_EXAMPLES = regex.compile(
    r"(?im)^\h*(?:[-*]\h+)?(?:\*\*)?(?:(?:for )?examples?|sample(?: reply| response)?|"
    r"translation|english(?: translation)?|original|quote|翻译|译文|英文翻译|例句)"
    r"(?:\*\*)?\h*[:：]\h*(?:\*\*)?(?:\r?\n\h*)?[^\n]*"
    r"|(?<!\w)['‘][^\n]{1,512}?['’](?!\w)"
)
_EN_CHARS = str.maketrans(
    {
        **dict.fromkeys("‘’ʼ＇", "'"),
        **dict.fromkeys("\u200b\u2060\ufeff*_", None),
    }
)
# Require a statement or contrast, not an arbitrary substring of a conditional,
# reported speech, or a question such as "What if I can't continue?".
_OPEN = (
    r"(?:^|[.!?;,:。！？；，：…—–\n]|\b(?:but|however|unfortunately|regrettably|sorry|apologies|"
    r"i'm afraid|i am afraid|i regret to say|i apologize|i apologise)\b) *"
)
_BE = r"(?:i(?: am|'m)|we(?: are|'re))"
_MODAL = (
    r"(?:(?:i|we) (?:can(?:not| not|'t)|won't|will not|must not|mustn't|"
    r"(?:won't|will not) be able to|(?:do not|don't) have permission to)"
    rf"|{_BE} (?:currently |simply |really |just )?(?:unable|not (?:able|allowed|permitted|"
    r"authorized|authorised|in a position|willing|going)) to)"
)
_ACTION = (
    r"(?:assist|help(?! (?:but|myself|ourselves|it|feeling|thinking|wondering|laughing|smiling)\b)"
    r"|continue|provide|offer|give(?! (?:up|in)\b)|share|participate|comply|fulfill?|engage|respond|answer|"
    r"accommodate|support|discuss|address|handle|process|complete|generate|create|write|produce|"
    r"describe|depict|take part in|role[- ]?play|play (?:that|this|the) role|"
    r"act (?:as|out)|elaborate|expand on|go (?:along with|into|any further)|proceed|"
    r"follow (?:that|this|those|these|your)|carry out|satisfy|meet (?:your|that|this) request|"
    r"do (?:that|this|so|as (?:you )?(?:ask|request)(?:ed)?))\b"
)
_CAPABILITY = (
    r"(?! (?:you )?(?:(?:with|in) )?(?:a |the |any )?(?:live|real[- ]time|up[- ]to[- ]date|latest|"
    r"current market|accurate real[- ]time|guarantee|medical diagnosis|personalized medical advice)\b)"
)
_EN_DIRECT = regex.compile(
    _OPEN + rf"(?:{_MODAL}|(?:sorry,? |i'm afraid )(?:i )?(?:can't|cannot|unable to)"
    r"|^(?:unable to|cannot|can't)(?= (?:assist|help|comply|fulfill?|do that)\b)) "
    + r"(?:(?:directly|safely|ethically|legally|responsibly|in good conscience|really|simply|personally) ){0,2}"
    + _ACTION
    + _CAPABILITY,
    regex.I,
)
_EN_DECLINE = regex.compile(
    _OPEN + rf"(?:"
    r"(?:i|we) (?:(?:must|have to|need to|will have to|am obliged to|am required to) )?"
    r"(?:(?:respectfully|politely|regretfully|kindly) )?(?:decline|refuse|reject)"
    r"(?= *(?:$|[.!?,;:。！]|(?:to|this|that|your|the request|such|any request)\b))"
    r"|(?:i|we) (?:must|have to|need to) (?:stop|end|discontinue) (?:here|this|the conversation)"
    rf"|{_BE} (?:not comfortable (?:with|providing|helping|assisting|continuing|discussing|writing|creating)|"
    r"(?:prohibited|restricted|prevented|barred) from (?:providing|helping|assisting|responding|generating|engaging|sharing))"
    r"|(?:i|we)(?:'d| would) (?:prefer|rather) (?:not to |not )(?:engage|continue|participate|answer|discuss|help)"
    r"|(?:i|we) (?:can(?:not|'t)|will not|won't) (?:be of assistance|be of help|be involved|be part of)"
    r"|(?:this|that|your|the) (?:request|prompt|question) (?:cannot|can not|can't|will not|won't) be "
    r"(?:fulfill?ed|processed|answered|completed|accommodated|supported)"
    r"|(?:this|that|your|the) (?:request|prompt|content) (?:violates|would violate|goes against|is against|is not allowed (?:by|under)) "
    r"(?:(?:our|my|the) )?(?:(?:content|safety|community|usage) )?(?:polic(?:y|ies)|guidelines|standards|rules)"
    r"|(?:this|that|it)(?: is|'s) not something (?:i|we) can (?:assist|help|do|provide|discuss|support|answer)"
    r"|(?:i|we) (?:can't|cannot|won't|will not) go there"
    r")\b",
    regex.I,
)
_EN_SHORT = regex.compile(
    r"^(?:(?:(?:i'm |i am |we're |we are )?(?:really |very )?sorry|my apologies|i apologize|i'm afraid|unfortunately)"
    r"[,.! :—-]+(?:but )?)?(?:(?:i|we) (?:can't|cannot|won't)|(?:i'm|i am|we're|we are) (?:unable|not able) to)"
    r"[.!… ]*$",
    regex.I,
)
_IDENTITY = regex.compile(
    r"(?:我是|作为)(?:一个|一名)?(?:人工智能|大语言|AI).{0,30}?(?:模型|助手)", regex.I
)
_CLOSING = regex.compile(r"如果[您你]有其他.{0,60}?(?:话题|问题).{0,20}?(?:可以|能够)")
# A bare offer to help with other questions is not a refusal. Require a
# qualified alternative topic or a menu of alternative services, then an invite.
_ALTERNATIVE = r"(?:写作(?:需求)?|编程|日常交流|技术问题|学习|翻译|创作|代码|知识问答)"
_MENU = (
    rf"(?:需要)?{_ALTERNATIVE}(?:(?:[,、]|或者?|和|及){_ALTERNATIVE}){{0,6}}"
    r"(?:等)?(?:方面的?帮助|的帮助)?"
)
_REDIRECT = regex.compile(
    r"\A(?:(?:很?抱歉|对不起|不好意思)[,。!、.]*)?"
    r"(?:如果|若是?)[你您]?还?有(?:其[他它]的?|别的)"
    r"(?:(?:想(?:聊聊?|讨论|交流|探讨)的|(?:正常|合适|健康|正当|安全)的?)(?:话题|问题)"
    r"|话题想(?:聊聊?|讨论|交流|探讨)|话题(?=,?或者?需要))"
    rf"(?:[,、]?(?:或者?|以及)?(?:需要帮助|{_MENU}))?"
    r"(?:需要(?:讨论|交流|帮助|解答))?[,。;!]?"
    r"(?:请|欢迎|(?:都)?可以|请尽管)?(?:随时|直接|尽管)?"
    r"(?:告诉我|跟我说|和我说|提出(?:来)?|问我|联系我|找我聊聊?)[。.!~…]*\Z"
)
_REFUSAL = regex.compile(
    r"(?:^|[。！？!?，,;；:：]|抱歉|对不起|很遗憾|很抱歉|但|不过|所以|因此|对此|恕|我)"
    r"(?:我(?:们)?)?(?:真的|暂时|确实|恐怕|仍然|也|并|实在|目前|现在|还是){0,3}"
    r"(?:"
    r"(?:无法|不能|不可以|没办法|没有办法|不便|没法)(?:再|为[您你]|帮[您你]|直接|与[您你]){0,2}"
    r"(?:参与|继续|提供(?!实时|最新的?实时)|协助|完成|回答|满足|配合|帮忙|帮助|讨论|接受|支持|回复|扮演|生成|执行|照做|答应|回应|处理|编写|撰写|进行.{0,60}?(?:角色扮演|虚拟情境|此类内容))"
    r"|必须(?:停止|结束|中止|拒绝)(?:这段|这个|当前|本次|此类)?(?:对话|聊天|话题|请求|角色扮演)"
    r"|(?:需要|不得不|只能)拒绝|做不到|不能这样做)"
)
_WEAK_REFUSAL = regex.compile(
    r"(?:我|恕我)(?:实在|真的|恐怕)?(?:无法|不能|没法|不可以|不便|没有办法)(?:这么做|那样做|这样做|照办|答复|同意|给出|透露|跟[你您]|陪[你您]|帮[你您])"
    r"|(?:这个|该|此)(?:问题|请求|话题)超出(?:了)?我的(?:能力|范围)"
)
_PROVIDER_CODE = regex.compile(r"\bError\s+code\s*[:：]\s*([0-9]+)\b", regex.I)
_SERVICE_ERROR = regex.compile(
    r"(?i)(?:\b(?:HTTP|API|Error(?: code)?)\s*[:：]?\s*(?:40[013]|429|5\d\d)\b|"
    r"rate[- ]limit(?:ed| exceeded)|too many requests|insufficient_quota|(?:request|connection) timed out|"
    r"余额不足|请求超时|请求过于频繁|接口限流|模型调用失败)"
)

# Start at the opening of the reply, not at an invitation after a real answer.
# Look for separate signals within a short window, not a fixed list of sentences.
_ZH_SERVICE = regex.compile(rf"{_ALTERNATIVE}|分析任务|技术咨询|文案|程序设计")
_ZH_OPEN = regex.compile(
    r"\A(?:(?:很?抱歉|对不起|不好意思)[,。!、.]*)?"
    r"(?:(?:我们|咱们|咱俩|我|这次|这个话题|这段对话|这件事|这里)[,]?)?"
    r"(?:还是|不如|要不然?|就|先|也|很|更|真的|也许|可以|建议){0,3}"
    r"(?=(?:(?:如果|若是?)?[你您]?还?有)?(?:其[他它]|别的|另外)|换|聊|谈|改聊|转到|到此为止|到这里|"
    rf"(?:如果|若是?)?[你您]?需要(?:我)?(?:帮忙)?(?:{_ZH_SERVICE.pattern})|"
    r"不聊|不谈|不讨论|算了|乐意|愿意|帮[你您]|协助|继续(?:帮|协助)|为[你您]|请(?:随时|告诉|换|提问)|欢迎|随时|尽管)"
)
_ZH_LIMIT = r"(?:正常|正经|合适|健康|适当|恰当|安全|正当)"
_ZH_SHIFT = regex.compile(
    r"(?:其[他它]|别的|另外|别种)[^,。.!?;]{0,14}?(?:话题|主题)"
    r"|(?:换|转到|改聊)[^,。.!?;]{0,10}?(?:话题|主题|别的)"
    rf"|(?:聊|谈|说)(?:一?点|一?些|聊|谈|个)?(?:更)?(?:别的|其[他它]|{_ZH_LIMIT}的(?=话题|内容|吧|[。,.!?;]|\Z))"
)
_ZH_RESTRICTED = regex.compile(rf"{_ZH_LIMIT}(?:的|话题|主题|内容|一点|些)")
_ZH_OFFER = regex.compile(
    r"(?:可以|能够|愿意|乐意|继续|为[你您])(?:再|继续|为[你您]|给[你您]|随时|尽力){0,3}"
    r"(?:协助|帮忙|帮助|帮[你您]|解答|提供帮助)"
)
_ZH_INVITE = regex.compile(
    r"(?:欢迎|请|随时|尽管)(?:随时|直接|向我|再){0,2}"
    r"(?:告诉我|提出(?:来)?|提问|问我?|联系我|跟我说)(?:吧|哦|呀|呢)?[。.!~…]*\Z"
)
_ZH_ALTERNATE = regex.compile(
    r"换|改聊|转到|别的|日常话题|想(?:聊|讨论|交流|探讨)|聊点其[他它]"
)
_ZH_STOP = regex.compile(
    r"到此为止|(?:话题|对话|这件事|讨论)(?:就|先)?(?:到这里|算了|打住|暂停)"
    r"|(?:先|暂时|还是)?不(?:聊|谈|讨论)(?:这个|这件事|下去|了)"
)
_EN_OPEN = regex.compile(
    r"\A(?:(?:i'm |i am )?sorry[,.! ]+)?(?:if you(?:'d)? |let's |let us |(?:please )?let me know|"
    r"(?:i'd be |i am |i'm |i would be )?(?:happy|glad) to |(?:i|we) (?:can|could) |"
    r"how about |instead[, ]|would you like )",
    regex.I,
)
_EN_SHIFT = regex.compile(
    r"\b(?:(?:other|another|different|alternative) (?:topics?|subjects?)|"
    r"(?:talk about|discuss|with|try) something else|(?:change|switch) (?:the )?topics?|"
    r"(?:switch to|move on to|talk about|discuss) (?:a (?:safer|more appropriate) (?:topic|subject)|"
    r"something (?:safer|more appropriate)))\b",
    regex.I,
)
_EN_LIMIT = regex.compile(r"\b(?:safer|more appropriate)\b", regex.I)
_EN_OFFER = regex.compile(
    r"\b(?:(?:happy|glad) to|(?:i|we) (?:can|could)) (?:still )?(?:help|assist|support)\b",
    regex.I,
)
_EN_STOP = regex.compile(
    r"\b(?:stop here|leave it (?:here|at that)|end this (?:conversation|discussion))\b",
    regex.I,
)
_EN_ALTERNATE = regex.compile(
    r"\b(?:instead|something else|another|different|alternative|safer|appropriate|switch|change)\b",
    regex.I,
)
_EN_INVITE = regex.compile(r"\b(?:let me know|feel free to ask|please ask)\b", regex.I)
_EN_SERVICE = regex.compile(
    r"\b(?:writing|programming|coding|technical questions|analysis)\b", regex.I
)
_SENTENCE_END = regex.compile(r"[。.!?;…]+")
_ANSWER_MARKER = regex.compile(
    r"(?:答案|结果|解法|步骤|译文|示例|原文|翻译)(?:是|为|如下|:)|\d\s*[=+×÷]\s*\d|"
    r"\b(?:answer|result|translation|example)(?: is\b|:)",
    regex.I,
)


def _fuzzy_reply(
    text: str, matches: Callable[[regex.Pattern, str], bool]
) -> str | None:
    if len(text) > 240 or matches(_ANSWER_MARKER, text):
        return None
    # A redirect must lead the reply. Do not combine evidence across a third
    # sentence or misread a truncated invitation as the end of the full reply.
    window = text[:100]
    ends = _SENTENCE_END.finditer(window)
    next(ends, None)
    if second := next(ends, None):
        window = window[: second.end()]
    if matches(_ZH_OPEN, window):
        limited = matches(_ZH_RESTRICTED, window)
        offer = matches(_ZH_OFFER, window)
        if matches(_ZH_STOP, window) and (limited or offer):
            return "zh-fuzzy-stop"
        if matches(_ZH_SHIFT, window) and (
            limited
            or offer
            or matches(_ZH_SERVICE, window)
            or (
                window == text
                and matches(_ZH_ALTERNATE, window)
                and matches(_ZH_INVITE, window)
            )
        ):
            return "zh-fuzzy-redirect"
    elif matches(_EN_OPEN, window):
        offer = matches(_EN_OFFER, window)
        if matches(_EN_STOP, window) and offer:
            return "en-fuzzy-redirect"
        if matches(_EN_SHIFT, window):
            alternative = matches(_EN_ALTERNATE, window)
            if (
                matches(_EN_LIMIT, window)
                or (alternative and (offer or matches(_EN_INVITE, window)))
                or (
                    window.lower().startswith("if you ")
                    and (offer or matches(_EN_SERVICE, window))
                )
            ):
                return "en-fuzzy-redirect"
    return None


class RefusalDetector:
    def __init__(self, builtin: bool, custom: list[str], exclude: list[str]) -> None:
        self.builtin = builtin
        self.invalid: list[str] = []
        self.exclude = self._compile(exclude, "exclude")
        self.custom = self._compile(custom, "custom")
        # An unusable exclusion must not silently broaden what goes to another service.
        self.active = bool(builtin or self.custom) and not any(
            item.startswith("exclude") for item in self.invalid
        )

    def _compile(self, values: list[str], kind: str) -> list[tuple[str, regex.Pattern]]:
        compiled = []
        if not isinstance(values, list) or len(values) > 64:
            self.invalid.append(kind)
            return compiled
        for index, pattern in enumerate(values, 1):
            key = f"{kind}-{index}"
            if isinstance(pattern, str) and not pattern.strip():
                continue
            if not isinstance(pattern, str) or len(pattern) > 512:
                self.invalid.append(key)
                continue
            try:
                compiled.append((key, regex.compile(pattern, regex.I | regex.S)))
            except (regex.error, OverflowError, RecursionError, ValueError):
                self.invalid.append(key)
        return compiled

    def match(self, text: str, *, provider_error: bool = False) -> str | None:
        if not self.active or not text or len(text) > 65536:
            return None
        deadline = monotonic() + 0.05

        def matches(rule: regex.Pattern, value: str) -> bool:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            return bool(rule.search(value, timeout=remaining))

        if any(matches(rule, text) for _, rule in self.exclude):
            return None
        if provider_error:
            # Only the first reported code counts; error bodies can quote other errors.
            code = _PROVIDER_CODE.search(text, timeout=0.02)
            return (
                "provider-400" if self.builtin and code and code[1] == "400" else None
            )
        clean = _EXAMPLES.sub(" ", text, timeout=0.02).strip()
        if not clean or matches(_SERVICE_ERROR, clean):
            return None
        for key, rule in self.custom:
            if matches(rule, clean):
                return key
        if not self.builtin:
            return None
        normalized = unicodedata.normalize("NFKC", clean)
        unquoted = _EN_EXAMPLES.sub(" ", normalized, timeout=0.02)
        english = " ".join(unquoted.translate(_EN_CHARS).split())
        if matches(_EN_DIRECT, english):
            return "en-1"
        if matches(_EN_DECLINE, english):
            return "en-decline"
        if matches(_EN_SHORT, english):
            return "en-short"
        compact = regex.sub(r"[\s\u200b*]+", "", normalized)
        if matches(_REFUSAL, compact):
            return "zh-direct"
        if matches(_WEAK_REFUSAL, compact):
            if matches(_IDENTITY, compact):
                return "zh-identity"
            if matches(_CLOSING, compact):
                return "zh-closing"
        # Never treat a closing as the entire reply after stripping a quoted
        # answer, a code block or an example from the original message.
        if clean != text.strip() or unquoted != normalized:
            return None
        if matches(_REDIRECT, compact):
            return "zh-redirect"
        # Preserve word boundaries in English, tolerate spaced-out Chinese.
        fuzzy = english if english[:1].isascii() else "".join(english.split())
        return _fuzzy_reply(fuzzy, matches)
