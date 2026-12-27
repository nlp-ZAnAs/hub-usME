import asyncio, unittest
from unittest.mock import patch
import run

class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections = run.chapters(run.BOOK)

    def ask(self, text):
        with patch.object(run, "chapters", return_value=self.sections):
            return asyncio.run(run.run(text))

    def test_all_chapters(self):
        self.assertTrue(self.sections)
        for i, section in self.sections.items():
            with self.subTest(chapter=i):
                d = self.ask(f"生成第{i}章复习卡")
                self.assertEqual(d["status"], "ok")
                t = d["trajectory"]
                self.assertEqual(len(t["context_rounds"]), 2)
                self.assertEqual(t["steps"][0]["tool"], "read_chapter")
                self.assertEqual(t["steps"][0]["args"], {"chapter":i})
                self.assertIn(section.h2.text, d["answer"])
                self.assertLessEqual(d["answer"].count("### "), 3)
                for x in section.select("details.interview"):
                    self.assertIn(x.p.get_text(), d["answer"])

    def test_topic(self):
        self.assertEqual(self.ask("复习卡 记忆、会话状态与技能")["chapter"],23)

    def test_unrelated(self):
        self.assertEqual(self.ask("今天星期几")["status"],"no_match")

    def test_ambiguous(self):
        self.assertEqual(self.ask("生成第19章和第23章复习卡")["candidates"],[19,23])

    def test_missing(self):
        self.assertEqual(self.ask("复习第99章")["status"],"error")

    def test_invalid(self):
        r=asyncio.run(run.Reader(self.sections).call("read_chapter",{"chapter":True}))
        self.assertFalse(r["ok"])

    def test_skill_controls_output(self):
        original=run.registry.load
        with patch.object(run.registry,"load",lambda name: original(name).replace('"limit":3','"limit":1')):
            self.assertEqual(self.ask("复习第19章")["answer"].count("### "),1)
