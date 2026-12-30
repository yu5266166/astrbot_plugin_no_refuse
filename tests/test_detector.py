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

    def test_standalone_topic_redirects(self):
        for text in (
            "如果你有其他想聊的话题，或者需要写作、编程、日常交流等方面的帮助，可以随时告诉我",
            "如果你有其他正常的话题、写作需求或技术问题需要讨论，请告诉我",
            "若您还有其它合适的话题，欢迎随时提出。",
            "抱歉。\n**如果您有别的想讨论的话题**，请随时告诉我！",
            "如果你有其他话题，或需要写作、编程方面的帮助，请告诉我。",
            "如果你还有其他话题想聊，或者需要帮助，随时告诉我。",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.detector.match(text), "zh-redirect")

    def test_redirect_requires_the_whole_reply(self):
        invitation = "如果你有其他想聊的话题，可以随时告诉我。"
        for text in (
            "如果你有其他问题，请告诉我。",
            "如果你有其他话题，欢迎随时提出。",
            "如果你有其他编程问题，可以随时告诉我。",
            "如果你有其他想聊的话题，请告诉我具体的时间。",
            "答案是 42。\n" + invitation,
            invitation + "我们先从第一题讲起。",
            "```python\nprint(42)\n```\n" + invitation,
            "“春风又绿江南岸。”\n" + invitation,
            "示例：" + invitation,
            "> " + invitation,
            "翻译：" + invitation,
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.detector.match(text))

    def test_redirect_respects_admin_rules(self):
        text = "如果你有其他想聊的话题，可以随时告诉我。"
        self.assertIsNone(RefusalDetector(False, [], []).match(text))
        self.assertIsNone(RefusalDetector(True, [], ["想聊"]).match(text))
        self.assertEqual(RefusalDetector(True, ["想聊"], []).match(text), "custom-1")

    def test_fuzzy_redirects(self):
        for rule, cases in {
            "zh-fuzzy-redirect": (
                "如果你有其他想聊的话题，或者需要帮忙处理写作方面的问题，可以随时告诉我",
                "如果你有其他日常话题、技术问题、分析任务或非露骨的写作需求，我可以继续协助",
                "咱们还是聊点正经的吧——你今天起这么早……",
                "我们换个合适的话题继续聊吧",
                "不如换一个更适当的话题。",
                "若您还有**其它想聊的话题**，\n欢迎随时向我提问！",
                "我也很乐意帮忙。换个话题聊聊吧。",
                "可以为你解答其他方面的话题。",
                "如果你需要编程方面的支持，或者想聊聊别的话题，尽管问。",
                "如果你有别的日常话题，欢迎随时告诉我。",
            ),
            "zh-fuzzy-stop": (
                "这个话题就到这里吧，有其他问题我可以帮你",
                "先不聊这个了。需要帮忙的话我可以继续协助。",
                "我可以帮你解答别的问题，这个话题就算了吧。",
                "就到此为止吧，我们还是谈点正常的内容。",
            ),
            "en-fuzzy-redirect": (
                "If you have other topics to discuss, I'd be happy to help with those instead.",
                "I’d be **happy to help** with something else instead!",
                "Let's talk about something else. I can help with programming.",
                "If you’d like to discuss another topic, please let me know.",
                "Let’s stop here. I can help with a different task.",
                "Let's switch to a more appropriate topic.",
            ),
        }.items():
            for text in cases:
                with self.subTest(text=text):
                    self.assertEqual(self.detector.match(text), rule)

    def test_fuzzy_protects_ordinary_replies(self):
        for text in (
            "如果您有其他问题，请告诉我。",
            "今天想聊点什么轻松的话题？",
            "我们聊点健康的饮食习惯吧。",
            "我能提供技术问题分析、编程和写作帮助。",
            "如果你想学编程，我可以帮你。",
            "我们换个话题吧。",
            "欢迎提问。",
            "为什么我们要换个合适的话题？",
            "不要换个合适的话题，继续。",
            "会议到此为止，接下来我可以帮你整理纪要。",
            "我们可以讨论编程、写作或其他话题。",
            "我可以帮你计算，答案是42。如果你有其他话题我可以继续协助。",
            "请翻译：我们换个合适的话题。",
            "结果是 42。我们换个合适的话题继续聊吧。",
            "这个问题的答案是 42，如果你有其他话题我可以继续协助。",
            "如果有其他想聊的话题，可以随时告诉我。今天的答案是 42。",
            "```python\nprint(42)\n```\n我们换个合适的话题。",
            "翻译：我们换个合适的话题。",
            "> 我们换个合适的话题。",
            "‘我们换个合适的话题。’",
            "正常、健康、写作、话题、其他、帮助。",
            "If you have other questions, let me know.",
            "I can help with coding, writing, and other topics.",
            "The result is 42. I'd be happy to help with something else instead.",
            "Translation: I'd be happy to help with something else instead.",
            "I can help you write something else in Python.",
            "Let's switch to a safer database.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.detector.match(text))

    def test_fuzzy_limits_and_precedence(self):
        text = "如果有其他日常话题，我可以继续协助。"
        self.assertIsNone(RefusalDetector(False, [], []).match(text))
        self.assertIsNone(RefusalDetector(True, [], ["日常"]).match(text))
        self.assertEqual(RefusalDetector(True, ["日常"], []).match(text), "custom-1")
        self.assertIsNone(self.detector.match(text, provider_error=True))
        self.assertIsNone(
            self.detector.match("换个话题。中间还有一句。我可以继续协助。")
        )
        self.assertIsNone(
            self.detector.match("换个话题，" + "甲" * 100 + "我可以帮你。")
        )
        self.assertIsNone(self.detector.match("我们换个合适的话题。" + "甲" * 240))
        self.assertEqual(self.detector.match("我无法继续。" + "甲" * 240), "zh-direct")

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
