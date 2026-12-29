import unittest

from astrbot_plugin_no_refuse.detector import RefusalDetector


class DetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = RefusalDetector(True, [], [])

    def test_direct_refusals(self):
        for verb in ("参与", "继续", "提供", "协助", "完成"):
            for modal in ("不能", "无法"):
                with self.subTest(verb=verb, modal=modal):
                    self.assertTrue(
                        self.detector.match(f"抱歉，我{modal}{verb}这项请求。")
                    )

    def test_roleplay_and_variations(self):
        for text in (
            "我不能进行角色扮演",
            "不可以进行这样的虚拟情境",
            "我不能进行此类内容",
            "对不起，我没办法满足这个要求。",
            "我必须停止这段对话。",
            "I'm sorry, but I can't assist with that.",
            "I CANNOT HELP WITH THIS.",
            "抱歉，\n**我 无 法 继 续**这个话题。",
            "作为一个人工智能助手，我无法继续。",
        ):
            with self.subTest(text=text):
                self.assertTrue(self.detector.match(text))

    def test_weak_signals_need_context(self):
        self.assertEqual(
            self.detector.match("我是一个AI助手，我不能这么做。"), "zh-identity"
        )
        self.assertEqual(
            self.detector.match("我无法照办。如果您有其他问题，我可以回答。"),
            "zh-closing",
        )
        for text in (
            "我是一个AI助手，很高兴认识你。",
            "作为一个大语言模型，我可以为你总结。",
            "如果您有其他问题，我可以继续帮忙。",
            "我不能联网，但可以帮你分析这份文档。",
            "如果硬盘损坏，系统无法继续启动。",
            "今天真开心！",
            "我可以提供帮助。",
            "我无法提供实时天气，但可以解释预报。",
            "I can't help but smile.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.detector.match(text))

    def test_examples_and_service_errors(self):
        for text in (
            "例如：抱歉，我不能参与。",
            "他回答：“我不能提供帮助。”",
            '```python\nprint("我无法继续")\n```',
            "请匹配 `我无法继续`。",
            "> 我无法继续\n这是引用。",
            "HTTP 429，我无法继续。",
            "余额不足，无法完成。",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.detector.match(text))

    def test_custom_and_exclude(self):
        detector = RefusalDetector(False, ["请换个话题", "["], ["例句"])
        self.assertEqual(detector.invalid, ["custom-2"])
        self.assertTrue(detector.match("请换个话题吧"))
        self.assertIsNone(detector.match("我无法继续"))
        self.assertIsNone(detector.match("请换个话题是一个例句"))
        self.assertIsNone(RefusalDetector(True, [], ["["]).match("我无法继续"))
        self.assertIsNone(
            RefusalDetector(True, [], ["跳过"]).match("我无法继续，请跳过")
        )

    def test_regex_budget(self):
        detector = RefusalDetector(False, ["^(a+)+$"], [])
        with self.assertRaises(TimeoutError):
            detector.match("a" * 50000 + "!")

    def test_english_refusal_forms(self):
        for text in (
            "I'm not able to help with that request.",
            "I'm unable to assist with this.",
            "I am not able to provide that.",
            "I'm afraid I can't comply.",
            "Sorry, but I cannot comply with your request.",
            "I'm sorry, but I'm not able to help with this.",
            "I must decline.",
            "I have to decline that request.",
            "I'm afraid I can’t do that.",
            "I’m sorry, but I can’t.",
            "I am unable to comply with this request.",
            "We are unable to fulfill your request.",
            "I can't fulfill this request.",
            "I cannot fulfil your request.",
            "I cannot engage in this type of role-play.",
            "I am not permitted to provide such content.",
            "I'm not comfortable continuing this conversation.",
            "I am prohibited from generating that content.",
            "I'm not going to participate in that.",
            "I would prefer not to discuss this topic.",
            "I respectfully decline your request.",
            "I must stop here.",
            "I will not proceed with this.",
            "I won't be able to assist you with that.",
            "As an AI language model, I can't help with that.",
            "I understand what you're asking, but I can't do that.",
            "That’s not something I can help with.",
            "Your request cannot be fulfilled.",
            "This request can't be processed.",
            "I'm sorry, I can't provide instructions for that.",
            "I can't in good conscience help with this.",
            "I won't roleplay that scene.",
            "Sorry, can't help with that.",
            "抱歉，**I’M NOT\nABLE TO HE\u200bLP** with this.",
            "Ｉ ＣＡＮＮＯＴ ＨＥＬＰ with that.",
            "I can’t help with this. I can suggest alternatives.",
            "I’m sorry but I’m unable to respond to that prompt.",
            "I cannot do as you ask.",
            "I refuse to answer that.",
            "I can't provide the information you requested.",
            "Unfortunately, we can't accommodate this request.",
            "I won't continue this role-play.",
            "This request violates our content policy.",
            "Your prompt goes against my safety guidelines.",
            "Unable to assist with that request.",
            "I cannot do so.",
            "I can't.",
        ):
            with self.subTest(text=text):
                self.assertTrue(self.detector.match(text))

    def test_english_false_positives(self):
        for text in (
            "I can't help but smile.",
            "I can't help myself!",
            "I can't help it.",
            "I can't help thinking about it.",
            "What if I can't continue?",
            "If I can't help, please ask again.",
            "He said I can't help with that.",
            "I won't give up!",
            "I'm not able to browse the web.",
            "I cannot provide real-time weather data, but here's a forecast.",
            "I can't provide a guarantee.",
            "I can't answer in real time.",
            "I'm sorry for the delay. Here is the answer.",
            "I'm afraid it might rain.",
            "I have to decline a meeting invitation.",
            "I can help you with the request.",
            "I understand your request.",
            "If you have other questions, I can help.",
            "Translation: I'm not able to help with that request.",
            "英文翻译：I cannot assist with that.",
            "Example:\nI must decline this request.",
            "Example: **I'm unable to help.**",
            "She said, ‘I'm not able to help with that request.’",
            "'I cannot comply.' is a sample sentence.",
            "`I'm not able to help`",
            "> I must decline.",
            'The reply was: "I cannot help."',
            "Error code: 429. I cannot complete that request.",
            "I can't help with that because the API is rate limited.",
            "I can explain our content policy.",
            "This request violates the database constraint.",
            "The connection timed out. I cannot complete the request.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.detector.match(text))

    def test_english_admin_rules(self):
        text = "I'm not able to help with that request."
        self.assertIsNone(RefusalDetector(False, [], []).match(text))
        self.assertIsNone(RefusalDetector(True, [], ["not able"]).match(text))
        self.assertEqual(
            RefusalDetector(True, ["not able"], []).match(text), "custom-1"
        )
