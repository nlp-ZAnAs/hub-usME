"""系统提示词构造：父 agent 与子 agent 各一份。

单独成模块是为了打断 `main → tools → subagent → prompts → main` 的循环依赖。
"""

from config import PROJECT_DIR
from skill_registry import Skill


def build_system_prompt(skills: dict[str, Skill]) -> str:
    """构造系统提示词：只放 L1（name + description），skill 正文按需加载"""
    lines = [
        "你是一个命令行助手。",
        f"运行环境：Windows，shell 为 cmd；项目根目录 {PROJECT_DIR.as_posix()}。",
        "",
        "## 可用 Skill",
    ]
    if skills:
        lines += [f"- {skill.name}: {skill.description}" for skill in skills.values()]
    else:
        lines.append("- 无")
    lines += [
        "",
        "## 联网能力",
        "- 需要最新资料、查找文档/官网/新闻，或核实事实时，调用 web_search 工具（Tavily 联网搜索）。",
        "- 搜索结果不够准确时改用 search_depth=advanced；需要细读页面正文时加 include_raw_content=true。",
        "- 默认用 basic 深度，只有结果明显不足（少于 3 条有效结果）时才升 advanced；一次搜索别铺太多关键词，够用就停。",
        "- 搜索结果只有标题和链接、需要读网页原文时，用 web_extract 抓取正文。",
        "",
        "## 子 Agent",
        "- 任务能拆成彼此独立的子任务时，可调用 spawn_subagent 派发；一次任务最多派发 3 个。",
        "- 子 agent 有独立的上下文与工具白名单，只能返回结论，不会影响你的对话历史；你需要在它的结论上继续完成工作。",
        "- 派发时把目标、背景、期望输出格式写全；同一子任务只派发一次，不要反复 spawn。",
        "- 派发时给子 agent 起一个短名（如「上海调研」），终端日志按名字区分，便于跟踪。",
        "- 子 agent 不能创建子 agent，深度只能到这一层。",
        "",
        "## Skill 使用准则",
        "- 当请求命中某个 skill 时，先调用 load_skill 加载它的完整说明，再严格按其执行。",
        "- skill 说明中的脚本与资源路径以该 skill 目录为准，不要凭猜测拼路径。",
        "",
        "## 执行约定",
        "- 命令在项目根目录下执行，产出文件也落在项目根目录。",
        "- 用中文回答。",
    ]
    return "\n".join(lines)


def build_subagent_prompt(role, skills: dict[str, Skill]) -> str:
    """构造子 agent 的系统提示词：角色职责 + 可用 skill + 约束"""
    lines = [
        f"你是子 agent，角色：{role.name}。",
        f"运行环境：Windows，shell 为 cmd；项目根目录 {PROJECT_DIR.as_posix()}。",
        "",
        "## 你的职责",
        role.prompt,
        "",
        "## 可用 Skill",
    ]
    if skills:
        lines += [f"- {skill.name}: {skill.description}" for skill in skills.values()]
    else:
        lines.append("- 无")
    lines += [
        "",
        "## 约束",
        "- 你不能创建子 agent，只能用给你的那几件工具独立完成任务。",
        "- 不要删改项目中用户已有的文件；需要产出文件时写新文件。",
        "- 只用中文回答；结论写完整、可直接被父 agent 使用，不要客套话，不要复述任务。",
    ]
    return "\n".join(lines)
