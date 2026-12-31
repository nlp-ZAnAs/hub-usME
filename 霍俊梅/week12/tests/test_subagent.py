"""subagent 机制的离线测试：monkeypatch 掉 llm_client.chat，不发真实 API 请求。

验证点：
- depth=0 的 Agent 能看到 subagent 工具
- depth>=max_depth 的 Agent 拿不到 subagent（即使显式勾选 / 默认全量工具）
- 主 Agent 调 subagent 时，子 Agent 的工具列表里没有 subagent（不能套娃）
- 子 Agent 的最终回答作为工具结果喂回主 Agent，child trajectory 记在 parent.children
- _exec_tool 的容错：非法 JSON / 未知工具 / handler 抛异常 都变成失败结果
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
import llm_client

USAGE = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "cost": 0}


class FakeChat:
    """按脚本依次返回 (output_text, tool_calls)；没脚本了就返回 FINAL。"""

    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls = []  # 每次调用时模型看到的工具名列表

    def __call__(self, messages, tools=None, temperature=0.0):
        self.calls.append([t["name"] for t in (tools or [])])
        if self.script:
            text, tool_calls = self.script.pop(0)
            return text, tool_calls, dict(USAGE)
        return "FINAL", [], dict(USAGE)


def use_fake_chat(monkeypatch, script=None):
    fake = FakeChat(script)
    monkeypatch.setattr(llm_client, "chat", fake)
    return fake


def test_depth0_sees_subagent(monkeypatch):
    fake = use_fake_chat(monkeypatch)
    agent.Agent().run("hi")
    assert fake.calls == [["subagent", "web_search"]]


def test_depth1_cannot_see_subagent_even_if_explicitly_enabled(monkeypatch):
    fake = use_fake_chat(monkeypatch)
    agent.Agent(depth=1, max_depth=1).run("hi", enabled_tools=["subagent"])
    assert fake.calls == [[]]


def test_depth1_default_tools_drop_subagent(monkeypatch):
    fake = use_fake_chat(monkeypatch)
    agent.Agent(depth=1, max_depth=1).run("hi")
    assert fake.calls == [["web_search"]]


def test_subagent_child_has_no_subagent_tool(monkeypatch):
    script = [(
        "",
        [{"call_id": "c1", "name": "subagent", "arguments": json.dumps({"task": "17*23=?"})}],
    )]
    fake = use_fake_chat(monkeypatch, script)
    a = agent.Agent(max_steps=3)
    t = a.run("算 17*23", enabled_tools=["subagent"])

    # 第 1 次是主 Agent，第 2 次是子 Agent，第 3 次是主 Agent 拿到结果后的收尾
    assert fake.calls[0] == ["subagent"]
    assert fake.calls[1] == []  # 关键断言：子 Agent 看不到 subagent 工具
    assert fake.calls[2] == ["subagent"]

    assert t.final_answer == "FINAL"
    assert [s.tool for s in t.steps] == ["subagent"]
    assert t.steps[0].args == {"task": "17*23=?"}
    assert len(a.children) == 1
    assert a.children[0].final_answer == "FINAL"


def test_subagent_empty_task_fails():
    r = agent.Agent()._run_subagent("", {"subagent"})
    assert not r.ok
    assert "task" in (r.error or "")


def test_subagent_blocked_when_not_enabled():
    # 白名单：enabled 里没有 subagent 时，即使模型幻觉出这个名字也调不动
    r = agent.Agent()._exec_tool("subagent", '{"task": "x"}', set())
    assert not r.ok
    assert "未启用" in (r.error or "")


def test_exec_tool_invalid_json():
    r = agent.Agent()._exec_tool("web_search", "not-json", {"web_search"})
    assert not r.ok
    assert "JSON" in (r.error or "")


def test_exec_tool_unknown_tool():
    r = agent.Agent()._exec_tool("nope", "{}", {"web_search"})
    assert not r.ok


def test_exec_tool_handler_exception_becomes_failure(monkeypatch):
    def boom(args):
        raise ValueError("boom")

    monkeypatch.setitem(agent.HANDLERS, "x", boom)
    r = agent.Agent()._exec_tool("x", "{}", {"x"})
    assert not r.ok
    assert "ValueError" in (r.error or "")
