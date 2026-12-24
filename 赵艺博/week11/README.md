# lecture-review 运行说明

本机在作业目录打开 PowerShell，运行以下命令。第一条用规则模式，第二条用本地模型选题。

    $py = "D:\BaiduNetdiskDownload\Agent开发学习资料\.asr\week11env\Scripts\python.exe"
    & $py -X utf8 run.py "生成第23章复习卡"
    & $py -X utf8 run.py --qwen

结果保存在 outputs。同章同模式再次运行会覆盖上次结果。Markdown 用来学习，JSON 用来检查触发和工具调用。

## 在其他机器复现

使用 Python 3.11 或以上版本及第十一周课程代码。将 WEEK11_CODE 改为包含 common、skills、harness 的 code 目录。附带的 sample.html 包含第 19、23 章，可直接演示。

    python -m pip install -r requirements.txt
    $env:WEEK11_CODE = "D:\课程\code"
    $env:REVIEW_BOOK = "$PWD\sample.html"
    python -X utf8 run.py "复习卡 记忆、会话状态与技能"
    python -X utf8 -m unittest -v

完整讲义由 REVIEW_BOOK 指定。章号使用阿拉伯数字。讲义需保留样例中的 section、article 和 details.interview 结构。

可选 --qwen 模式另装 torch 和 transformers，并将 QWEN_PATH 设为本地 Qwen3-0.6B 模型目录。实测 torch 2.15.0+xpu 和 transformers 5.23.0，使用 CPU。运行无需云端接口。提交包不含课程框架、模型和虚拟环境。

## 网页版

双击「启动复习助手.cmd」，或在配置好的 Python 环境执行 python -X utf8 webapp.py。使用 http://127.0.0.1:18761/ 访问，保留服务窗口。页面默认演示第 19 章，点击题目展开答案，切换到执行轨迹可下载 JSON。网页结果仅保存在当前页面，需要留存时请下载。缺少完整讲义时自动使用 sample.html。
