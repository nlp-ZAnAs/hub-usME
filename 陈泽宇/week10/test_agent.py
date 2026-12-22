"""Deterministic protocol and failure-path checks using local fixtures only."""
import json
import unittest
from unittest.mock import patch

import requests

from agent import parse_plan, run_agent
from evaluate import grade
from search import bing_search, clean_url, request_provider, wiki_search


class StubModel:
    def __init__(self, reply="蓝河市"):
        self.reply = reply

    def plan(self, question):
        return '<tool_call>{"name":"web_search","arguments":{"query":"示例馆 地址","topic":"示例馆"}}</tool_call>'

    def select(self, question, evidence):
        return self.reply


def success(*args, **kwargs):
    return [
        ({"provider":"bing","status":"timeout"}, []),
        ({"provider":"wikipedia","status":"ok"},
         [{"url":"https://example.org/museum", "title":"示例馆", "kind":"encyclopedia_intro",
           "text":"示例馆位于蓝河市西侧，馆藏分为三类。"}])
    ]


class AgentTests(unittest.TestCase):
    def test_real_quote_and_url_are_linked(self):
        result = run_agent(StubModel(), "示例馆在哪里？", search=success)
        self.assertEqual(result["answer"], "蓝河市 [1]")
        self.assertEqual(result["sources"][0]["url"], "https://example.org/museum")
        self.assertTrue(grade({"accept":["蓝河市"]}, result, "未知")["citation_valid"])

    def test_invalid_plan_cannot_invoke_a_different_function(self):
        self.assertIsNone(parse_plan('<tool_call>{"name":"exec","arguments":{}}</tool_call>', "示例馆在哪里"))
        self.assertIsNone(parse_plan(StubModel().plan(""), "另一个主体"))
        self.assertIsNone(parse_plan("<tool_call>{", "示例馆"))

    def test_generated_unverified_answer_is_not_displayed(self):
        result = run_agent(StubModel("不存在的地名 https://wrong.example"), "示例馆在哪里？", search=success)
        self.assertEqual(result["mode"], "retrieved_passage")
        self.assertNotIn("wrong.example", result["answer"])
        self.assertTrue(result["answer"].startswith(result["sources"][0]["passage"]))

    def test_unrelated_result_and_empty_set_lead_to_abstention(self):
        def unrelated(*args, **kwargs):
            return [({"provider":"bing","status":"ok"},
                     [{"url":"https://example.org/else","title":"外地交通","kind":"web_snippet",
                       "text":"这里的火车站位于其他城市。"}])]
        result = run_agent(StubModel(), "示例馆在哪里？", search=unrelated)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["sources"], [])
        self.assertLessEqual(len(result["searches"]), 2)

    def test_network_failure_is_distinct_from_empty_results(self):
        def down(*args, **kwargs):
            return [({"provider":"bing","status":"timeout"}, [])]
        result = run_agent(StubModel(), "示例馆在哪里？", search=down)
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(grade({"accept":[]}, result, "")["answer_hit"])

    def test_rejection_causes_a_bounded_retry(self):
        result = run_agent(StubModel("资料不足"), "示例馆在哪里？", search=success)
        self.assertEqual(len(result["searches"]), 2)
        self.assertFalse(result["sources"])

    def test_bad_url_and_timeout(self):
        self.assertIsNone(clean_url("javascript:alert(1)"))
        self.assertIsNone(clean_url("https://name:pwd@example.org"))
        def timeout(*args):
            raise requests.Timeout()
        metadata, documents = request_provider("fake",timeout,"示例",1)
        self.assertEqual(metadata["status"],"timeout")
        self.assertEqual(documents,[])

    @patch("search.fetch")
    def test_rss_sanitizes_markup_and_rejects_html_challenge(self, fetch):
        fetch.return_value = b"<rss><channel><item><title>Example</title><link>https://example.org/a</link><description>One &lt;b&gt;two&lt;/b&gt;</description></item></channel></rss>"
        self.assertEqual(bing_search("test",1)[0]["text"],"One two")
        fetch.return_value = b"<html><body>challenge</body></html>"
        meta, _ = request_provider("bing",bing_search,"test",1)
        self.assertEqual(meta["status"],"invalid_response")

    @patch("search.fetch")
    def test_wiki_empty_and_provider_error(self, fetch):
        fetch.return_value = json.dumps({"query":{"pages":[]}}).encode()
        self.assertEqual(wiki_search("test",1), [])
        fetch.return_value = b'{"error":{"code":"blocked"}}'
        meta, _ = request_provider("wiki",wiki_search,"test",1)
        self.assertEqual(meta["status"],"invalid_response")


if __name__ == "__main__":
    unittest.main()
