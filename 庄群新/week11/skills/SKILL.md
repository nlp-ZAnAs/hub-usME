---
name: week11-skill-hub
description: 第十一周作业 · Skills 机制练习总入口（本地样本）。仅当在本周目录内梳理、讲解、挂载或校验两个示范 skill（工具台账 dev-environment、每周学习流程 ai-week-workflow）及其文件关联时使用；不用于真实调用这些 skill 去跑环境、建周作业目录或执行命令。
triggers: skill, 技能, 渐进披露, 二级关联, 台账, 工作流, 作业目录, 关联关系
---

# 第十一周 · Skills 样本总引导（Hub）

> 本目录是**教学样本**：两个真实使用过的 skill 被复制到这里，用来演示
> week11 课件讲的「索引常驻 → 正文按需 → 引用层下沉」三层渐进式披露，
> 以及总引导（一级）→ 子 skill（二级）→ 引用/脚本（三级）的关联结构。
> 网页视图见 `../index.html`（能力清单 + 关联关系图）。

## 一、三层结构（渐进式披露）

| 层级 | 位置 | 常驻窗口成本 | 什么时候读 |
|---|---|---|---|
| 一级 · 总引导 | 本文件 `skills/SKILL.md` | 几十 token | 始终在：只写「有哪些 skill、各管什么、何时用」 |
| 二级 · 子 skill 正文 | `dev-environment/SKILL.md`、`ai-week-workflow/SKILL.md` | 每个几百 token | 判定命中对应场景后，才把正文搬进窗口 |
| 三级 · 引用 / 脚本 | 各 skill 下 `references/`、`assets/`、`scripts/` | 平时 0 | 做到对应步骤再打开；脚本按需执行 |

## 二、子 skill 索引（二级路由表）

| 子 skill | 一句话能力 | 何时用（触发） | 不用于 |
|---|---|---|---|
| [dev-environment](dev-environment/SKILL.md) | 本机 Windows 开发工具/SDK/运行时的路径、版本与 PATH 状态台账 | 要调用编译器、SDK、conda/Python、Node、git、IDE 等工具前，先核对全路径与版本 | 业务逻辑、学习流程编排、跑实验报告 |
| [ai-week-workflow](ai-week-workflow/SKILL.md) | AI 课程每周学习与作业的标准流程（梳理 → 讲代码 → 适配 → 实验 → 交付） | 某一周课件/作业的学习梳理、讲课件代码、适配本机、做实验、写报告 | 通用编程、简历撰写、飞书办公、与本周课程无关的问题 |

## 三、二级到三级的关联（点开正文后才看得到）

### dev-environment
```
dev-environment/SKILL.md
├── references/toolchain.md      ← 全量工具台账（JDK / Android SDK / Gradle / conda / Node / git / IDE …）
├── references/build-stack.md    ← 本机已验证 Android 版本栈与踩坑记录
└── scripts/check_paths.ps1      ← 23 条关键路径 Test-Path 体检，输出 OK/MISSING
```
关联：SKILL.md 的「使用规则 1、4」指向 toolchain.md；「规则 5」指向 build-stack.md；
build-stack.md 的「环境排查顺序第 4 步」调用 check_paths.ps1。

### ai-week-workflow
```
ai-week-workflow/SKILL.md
├── references/environment.md          ← 本机环境快照（版本 / CUDA / 字体 / 4GB 显存配置）
├── references/experiment-template.md  ← 实验卡模板、报告骨架、汇总表头、合格判定
├── assets/check_env.py               ← 通用环境自检（依赖 → 模型路径 → 数据条数 → 前向）
└── scripts/init_week.ps1              ← 新建 weekNN 目录：复制 code / 清产物 / 硬链接权重 / 放自检
```
关联：SKILL.md「阶段 2 适配」由 init_week.ps1 落地、check_env.py 复制到作业根目录；
「阶段 3 实验」卡格式取自 experiment-template.md；环境细节查 environment.md。

## 四、设计要点（对照课件考点）

1. **description 写触发条件，不写功能介绍**：每个子 skill 的 description 都点名「什么时候用、什么时候别用」，命中才被想起来。
2. **机器词表与模型语句分开**：frontmatter 里 `triggers` 供规则匹配，`when_to_use` 类人话正文供模型判断，避免整句做子串匹配导致 0 命中。
3. **引用层不占常驻成本**：台账、模板、脚本都在三级目录，索引里只留指针；skill 越多，这套分层省得越多。
4. **样本只读**：本目录文件是复制出来的练习副本；真实生效的 skill 仍在 `.user_skills/` 下，改动真实台账请回原位置。
