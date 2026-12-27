# 第十一周作业 · 交作业前的文件检查 Skill

我每周都要把代码、实验图和已执行的 Notebook 整理到一个 `weekXX` 文件夹，再发起课程 PR。最容易漏掉的是 README 引用了没带上的图、Notebook 保存了报错，或依赖文件落在上级目录。为此我写了 [homework-check](skills/homework-check/SKILL.md)，用 [Harness](harness.py) 按需加载并执行。

这套工具给出只读检查报告，最终交付由本人审查决定。默认模式只需要 Python 和 PyYAML。实测还在本地 GPU 上使用 Qwen 复核了检查结果，所有模型输出均保存在运行记录中。

## 1. 直接试用

在 `week11/` 下运行。推荐 Python 3.11，已在 Windows 和中文路径上验证。

```powershell
python -m pip install -r requirements.txt
python harness.py --list
python harness.py "提交前检查一下我的作业" --target .
python harness.py '$homework-check' --target . --json
python harness.py "请解释交叉熵"
```

查看其他周时，把 `--target .` 改成对应目录，例如 `--target "../week10"`（两周目录并列时）。PowerShell 中用单引号传入显式技能名，保留美元符号。加 `--json` 可看到触发词、加载阶段、检查项目及各文件的明细。

第十周作业的实际检查结果如下。

```text
week10 · 静态检查通过，等待本人审查
候选文件 11 个，Python 4 个，本地链接 5 处，Notebook 1 个。
修复项 0 个，复核项 0 个。
search_report.ipynb　执行序号 5/5，已存输出 6 条，其中图像 1 条。
```

## 2. Harness 如何使用 Skill

1. **索引**。扫描项目内 `skills/*/SKILL.md`，只读取 YAML 头部。名称、描述和使用时机组成索引。机器匹配用单独的触发词字段。
2. **匹配**。例如“交作业前帮我检查一下”会命中；也能用 `$homework-check` 指定。无关请求停在索引阶段。缺目标路径时返回 `need_target`。
3. **加载正文与脚本**。正文中的 JSON 声明工具、脚本、参考资料、检查项及体积阈值。Harness 通过已注册的 `inspect_submission` 执行 [检查脚本](skills/homework-check/scripts/check_submission.py)。测试中修改了临时 Skill 副本的体积阈值，相同输入的复核项随之改变。
4. **加载参考资料**。只有候选清单里有 Notebook 时，才读取 [Notebook 判定口径](skills/homework-check/references/notebook.md)。模型模式下，索引、正文和已命中的参考资料进入上下文。
5. **复核并出报告**。模型只接收检查摘要，报告的文件位置和最终状态取自脚本。脚本会编译检查目标 Python 源码、解析 JSON 和检查 README 中的本地行内链接。目标目录里的程序和 Notebook 单元不会在预检时执行。

示例中的 Python 和 notebook 规则采用我自己的课程交付习惯。脚本把语法错误、缺少 README、链接失效和已保存的异常列为 `fix`。缺少依赖清单、无执行序号、无保存输出、单文件超过 25 MiB 等情况列为 `review`。没有发现问题时返回 `pass`。命令行在 `fix` 和 `need_target` 时退出码为 1，参数或运行失败为 2。

## 3. 真实项目与可重复实验

对第八至十周的作业分别运行了 Harness。三份目录的静态检查均通过，合计 54 个候选文件、16 个 Python 文件和 19 处 README 本地链接。表中执行记录指磁盘上已保存执行序号的代码单元。

| 作业 | 候选文件 | Python | 本地链接 | 有执行记录的单元 | 已存图像 |
|---|---:|---:|---:|---:|---:|
| week08 文本匹配 | 27 | 7 | 8 | 5/5 | 2 |
| week09 工具调用 | 16 | 5 | 6 | 3/3 | 1 |
| week10 联网搜索 | 11 | 4 | 5 | 5/5 | 1 |

[已执行 Notebook](skill_report.ipynb) 中还演示了一个临时作业。第一次检查指出了 `README.md` 第 1 行图像缺失和 `experiment.ipynb` 第 1 个单元保存的 ValueError。更新这两个临时文件后，再次执行通过。

### 按需加载省下多少上下文

通过 [课程兼容实验](course_demo.py) 将老师的技能注册表指向本作业的技能目录，调用原版 `match`、`load` 和 `ContextManager.build`。在同一条用户问题上，使用 Qwen2.5 tokenizer 实测技能块的累计长度。

| 进入上下文的内容 | 技能块 token 数 |
|---|---:|
| 索引 | 82 |
| 索引和正文 | 359 |
| 索引、正文和 Notebook 说明 | 518 |

对无关问题，只有索引会常驻技能上下文，相比三层都加载少 436 个 token。这个数字只计算技能块。独立 Harness 的规则模式可以直接跳过模型推理。[课程上下文记录](results/course_context.json)

### 模型能否准确复核

14 个临时场景均通过预期状态、问题类别和加载阶段检查。其中 3 个请求未命中、1 个请求缺少路径，另 10 个调用了检查脚本。加上 3 个真实周作业，模型在每种提示下复核了 13 份报告。

![技能加载成本与复核对照](results/comparison.png)

| 同一本地 Qwen 模型 | 与脚本一致 | 观察 |
|---|---:|---|
| 基础提示 | 6/13 | 全部输出 pass，漏掉了修复项和复核项 |
| 计数与示例 | 12/13 | 把未执行 Notebook 判为 fix，脚本定为 review |

基础提示包含问题、错误计数和问题代码。第二种写法把返回格式固定为计数对，并增加 6 个示例。输入结构与示例同时发生变化，差异只能归于整套提示。这个实验衡量模型对检查分级的理解，文件问题的发现仍依靠脚本。样例规模较小，结论只限本题集。[基础提示记录](results/basic.json) · [带示例记录](results/evaluation.json)

## 4. 复现命令

```powershell
# 6 项回归测试、14 个临时样例
python test_harness.py
python evaluate.py --out runs/fixtures.json

# 添加真实目录，可以多次传 --target
python evaluate.py --target . --out runs/local.json

# 安装后打开 skill_report.ipynb，重跑临时样例并复算归档数据
python -m pip install -r requirements-notebook.txt

# 可选模型复核，首次使用会下载固定版本的 Qwen2.5-0.5B-Instruct
python -m pip install -r requirements-model.txt
python harness.py "作业预检" --target . --llm --json
python evaluate.py --llm --prompt-style basic --out runs/basic.json
python evaluate.py --llm --prompt-style examples --out runs/examples.json

# 需要老师的 code 目录和本地 tokenizer.json
python course_demo.py --course-code "../code" --tokenizer "模型目录/tokenizer.json" --output runs/course_context.json
```

模型对照实测通过 `--model-dir` 指向已缓存的 Qwen2.5-0.5B-Instruct，在 RTX 4060 Laptop GPU 上执行。要复现归档中的 13 次模型复核，两次 evaluate 命令都需额外传入三个历史作业目录，例如 `--target ../week08 --target ../week09 --target ../week10`。每个目录按本机实际位置填写。只带临时样例也可以独立运行。

## 5. 使用范围

- 候选文件统计按脚本内的目录排除表计算，包含隐藏文件，跳过缓存、虚拟环境和 runs 等目录。只检查 README 的常见 Markdown 行内本地链接，外部网址和锚点内容未验证。
- 依赖清单检查只核对文件是否存在。Notebook 只读已存记录。项目能否在新环境完整运行仍需实际复现。
- 本作业包内的 Skill 与 Harness 可整体复制。核心命令不依赖老师的源代码，`course_demo.py` 单独用于课程兼容性演示。

预计提交目录为 `陈泽宇/week11/`。
