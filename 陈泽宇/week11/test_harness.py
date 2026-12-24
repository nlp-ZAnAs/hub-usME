"""Regression checks for real dispatch, resource boundaries and changing skill rules."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import SKILLS, resource, run


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.target = self.work / "week99"
        self.target.mkdir()
        (self.target/"main.py").write_text("raise SystemExit(7)\n", encoding="utf-8")
        (self.target/"requirements.txt").write_text("# local\n", encoding="utf-8")
        (self.target/"README.md").write_text("[入口](main.py)\n",encoding="utf-8")

    def test_unmatched_skips_body_and_target(self):
        with patch("harness.load_skill", side_effect=AssertionError("unexpected body read")):
            result = run("解释 Transformer", self.work/"nonexistent")
            self.assertEqual(result["status"],"not_matched")

    def test_configuration_in_the_loaded_body_changes_execution(self):
        source = self.work / "skills"
        shutil.copytree(SKILLS, source)
        entry = source / "homework-check" / "SKILL.md"
        changed = entry.read_text(encoding="utf-8").replace('"review_mib": 25','"review_mib": 0')
        entry.write_text(changed,encoding="utf-8")
        with patch("harness.SKILLS", source):
            report = run("作业预检", self.target)["result"]
        self.assertEqual(report["counts"]["reviews"],3)
        self.assertTrue(all(f["code"] == "large_file" for f in report["findings"]))

    def test_explicit_name_and_no_execution(self):
        (self.target/"main.py").write_text(
            "from pathlib import Path\nPath(__file__).with_name('ran').touch()\n", encoding="utf-8")
        report = run("$homework-check", self.target)
        self.assertEqual(report["status"],"pass")
        self.assertFalse((self.target/"ran").exists())
        self.assertNotIn("reference",[s["stage"] for s in report["trace"]])

    def test_skill_resource_must_stay_in_its_section(self):
        with self.assertRaises(ValueError):
            resource(SKILLS/"homework-check", "scripts/../SKILL.md","scripts")

    def test_ignored_cache_is_not_a_deliverable_link(self):
        cache = self.target / "__pycache__"
        cache.mkdir()
        (cache/"temp.py").write_text("pass", encoding="utf-8")
        (self.target/"README.md").write_text("[缓存](__pycache__/temp.py)\n",encoding="utf-8")
        report = run("检查作业目录", self.target)["result"]
        self.assertEqual([f["code"] for f in report["findings"]],["broken_link"])

    def test_spaces_in_portable_link_and_code_example(self):
        (self.target/"my report.md").write_text("review",encoding="utf-8")
        (self.target/"README.md").write_text(
            "[报告](my%20report.md#summary)\n~~~\n[示例](missing.py)\n~~~\n",encoding="utf-8")
        result = run("检查作业目录", self.target)["result"]
        self.assertEqual(result["counts"]["local_links"],1)
        self.assertEqual(result["status"],"pass")


if __name__ == "__main__":
    unittest.main()
