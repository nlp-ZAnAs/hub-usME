# 第十一周 · 作业目录说明

## 本周作业：Skills 机制练习

把两个真实在用的 skill 复制到本目录，搭出「总引导 → 子 skill → 引用/脚本」的二级关联与渐进披露结构，并用网页展示各 skill 的能力与文件关联关系。

## 目录结构

```
week11/
├── README.md                  本说明
├── index.html                 网页：skills 能力清单 + 文件关联关系图（浏览器直接打开）
└── skills/
    ├── SKILL.md               一级 · 总引导（Hub）：索引常驻，路由到两个子 skill
    ├── dev-environment/       二级 · 工具台账 skill
    │   ├── SKILL.md
    │   ├── references/toolchain.md      全量工具台账
    │   ├── references/build-stack.md    Android 版本栈与踩坑
    │   └── scripts/check_paths.ps1      路径体检脚本
    └── ai-week-workflow/      二级 · 每周学习流程 skill
        ├── SKILL.md
        ├── references/environment.md        环境快照
        ├── references/experiment-template.md 实验卡/报告模板
        ├── assets/check_env.py               环境自检脚本
        └── scripts/init_week.ps1             新建周作业目录脚本
```

## 学习口径

- 本目录为**练习样本**：复制自真实 `.user_skills/`，不改原 skill。
- 三层渐进式披露：一级总引导常驻；二级正文命中才读；三级 references/assets/scripts 做到对应步骤再取。
- 网页 `index.html` 为单文件、无外部依赖，离线可打开；数据内联在页面里。
