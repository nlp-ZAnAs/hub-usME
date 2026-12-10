"""Deterministic checks for the calculator, registry, and message loop."""
import json
import unittest

from agent import InvalidCall, parse_response, run_agent
from evaluate import answer_ok, process_ok
from toolbox import Toolbox, calculate


class FakeModel:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.inputs = []

    def reply(self, messages, specs):
        self.inputs.append((list(messages), list(specs)))
        return next(self.answers), {"seconds":0, "prompt_tokens":0, "new_tokens":0}


def call(name, arguments):
    return "<tool_call>" + json.dumps({"name":name,"arguments":arguments},ensure_ascii=False) + "</tool_call>"


class Tests(unittest.TestCase):
    def test_decimal_and_unicode_operators(self):
        self.assertEqual(calculate("(０.１＋0.2)×3")["value"], "0.9")
        self.assertEqual(calculate("-5+23/2")["value"], "6.5")

    def test_invalid_arithmetic(self):
        self.assertEqual(calculate("20 / 0")["code"], "division_by_zero")
        for expr in ("2**10", "1//2", "1_000+1", "2=2", "a+1", "1+" * 100):
            self.assertEqual(calculate(expr)["code"], "invalid_expression")

    def test_registry_handles_aliases_and_rejects_invalid_arguments(self):
        tools = Toolbox()
        self.assertEqual(tools.call("lookup_price", {"item":"中性笔"})["price"], "3.75")
        self.assertEqual(tools.call("lookup_price", {"item":"订书机"})["code"], "empty")
        self.assertEqual(tools.call("calculator", {"expression":123})["code"], "invalid_arguments")
        self.assertEqual(tools.call("other", {})["code"], "unknown_tool")

    def test_parser_rejects_incomplete_frame(self):
        for broken in ("<tool_call>{", "<tool_call>{a}</tool_call>",
                       "<tool_call>{\"name\":9,\"arguments\":{}}</tool_call>"):
            with self.assertRaises(InvalidCall):
                parse_response(broken)

    def test_multiple_calls_are_returned_after_one_assistant_turn(self):
        requests = call("lookup_price", {"item":"签字笔"}) + call("lookup_price", {"item":"橡皮"})
        scripted = FakeModel(requests, call("calculator", {"expression":"3.75*2+1.40"}), "8.9元")
        result = run_agent(scripted, "买两支签字笔和一块橡皮共多少钱", Toolbox())
        callback = scripted.inputs[1][0]
        self.assertEqual([row["role"] for row in callback[-4:]], ["user","assistant","tool","tool"])
        self.assertEqual([json.loads(row["content"])["price"] for row in callback[-2:]], ["3.75","1.40"])
        case = {"value":"8.9","unit":"元","phases":[
            [["lookup_price","item","橡皮"],["lookup_price","item","签字笔"]],
            [["calculator","value","8.9"]],
        ]}
        calls = [c for step in result["trace"] for c in step["calls"]]
        self.assertTrue(process_ok(case, calls))
        self.assertTrue(answer_ok(case, result))

    def test_same_response_cannot_prove_tool_dependency(self):
        requests = call("lookup_price", {"item":"签字笔"}) + call("calculator", {"expression":"3.75*2"})
        result = run_agent(FakeModel(requests,"7.5元"), "两支多少钱", Toolbox())
        case = {"phases":[[["lookup_price","item","签字笔"]],[["calculator","value","7.5"]]]}
        self.assertFalse(process_ok(case, result["trace"][0]["calls"]))

    def test_repeated_call_is_reused_and_rounds_are_bounded(self):
        request = call("calculator", {"expression":"1+1"})
        result = run_agent(FakeModel(request,request), "算一算", Toolbox(), max_rounds=2)
        self.assertEqual(result["status"],"round_limit")
        saved = result["trace"][1]["calls"][0]
        self.assertTrue(saved["repeated"])
        self.assertEqual(saved["result"]["repeat_of"],"1.1")

    def test_quantity_clarification_accepts_units(self):
        case = {"intent":"clarify"}
        for text in ("请告诉我需要买多少件。", "需要购买几本？"):
            self.assertTrue(answer_ok(case, {"status":"answered","answer":text}))
        self.assertFalse(answer_ok(case, {"status":"answered","answer":"数量为 1，共 6.25 元。"}))


    def test_disabled_tools_never_run(self):
        model = FakeModel(call("calculator", {"expression":"1+1"}))
        result = run_agent(model,"算一算",Toolbox(),tools=False)
        self.assertEqual(model.inputs[0][1], [])
        self.assertEqual(result["status"],"tools_disabled")
        self.assertEqual(result["trace"][0]["calls"], [])


if __name__ == "__main__":
    unittest.main()
