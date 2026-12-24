---
name: dev-environment
description: 本机 Windows 开发与编译环境的工具地址、版本、安装目录台账。但凡需要调用命令行编译器、构建脚本、JDK/JRE、Android SDK（adb/sdkmanager/NDK/CMake/emulator）、Gradle、Maven、conda/Python、Node、git、模拟器、IDE 或定位任何开发工具路径之前，必须先读本 skill 核对路径与版本；下载/安装新工具、新版本 SDK、新运行环境后，也要把地址回写进台账。适用于 Android/Gradle/Kotlin 构建、Python/conda 脚本运行、前端 Node 命令、Maven 构建、Git 操作、环境排查与路径失效修复等场景。
---

# 本机开发环境台账（dev-environment）

本 skill 是这台 Windows 机器上所有开发相关工具、编译环境、运行时与缓存目录的统一登记处。路径以本机实测为准，调用前先核对，不要凭印象假设工具在 PATH 上。

## 使用规则

1. **先查台账再调用工具**：需要执行编译器、构建工具、SDK 命令、脚本解释器或定位安装目录时，先打开 [references/toolchain.md](references/toolchain.md) 找到对应条目，使用其中的全路径；不要直接敲命令名指望 PATH 命中。
2. **不在 PATH 的工具必须写全路径**：Gradle、Kotlin 编译器、KSP、sdkmanager 等不在 PATH；台账中标注「不在 PATH」的条目，命令行调用时一律写完整可执行文件路径。
3. **调用前复核存在性**：对写进命令的路径先 `Test-Path -LiteralPath <路径>` 核实；若已失效（版本升级、目录迁移、卸载），先重新定位真实路径再使用，并在台账中更正。
4. **新增即回写**：后续安装/下载了任何新工具、新版本 SDK、新 JDK、新 conda 环境、新 IDE 或新版本构建链，完成后立刻在 [references/toolchain.md](references/toolchain.md) 对应分类追加一行：名称/版本、可执行文件或根目录全路径、是否在 PATH、备注（用途/注意事项）。版本升级时同步更新版本号与路径，删除已卸载工具的条目。
5. **Android 构建另见版本栈**：搭 Android/Kotlin 工程、排编译版本兼容问题时，先读 [references/build-stack.md](references/build-stack.md)，其中记录了本机已验证可编译的成熟版本组合与已知坑。

## 固定偏好（长期有效，直接遵守）

- **Python 只用 conda 环境 `py312`**：解释器全路径 `C:\Users\Corey1016\.conda\envs\py312\python.exe`；base 环境（`D:\miniconda3`）为空，不要用 base python 跑脚本。
- **Git 有时不在 PATH**：优先使用全路径 `C:\Program Files\Git\cmd\git.exe`；若 `git` 命令未命中，不要反复重试，直接写全路径。
- **本地 embedding 模型固定为 Qwen3-Embedding-0.6B**：权重目录 `D:\BaiduNetdiskDownload\Qwen3-Embedding-0.6B`，环境变量 `QWEN3_EMBEDDING_PATH`，全局配置在 `C:\Users\Corey1016\.config\models.json`；需要 embedding 时直接加载该目录，不要重新下载。

## 资源

- [references/toolchain.md](references/toolchain.md) —— 全量工具台账：JDK/JBR、Android SDK 及子组件、Gradle/Maven、conda/Python、Node、Git、IDE、其他工具、缓存与工作目录，含版本号与 PATH 状态。
- [references/build-stack.md](references/build-stack.md) —— 本机已验证的 Android 构建版本栈、兼容要点与踩坑记录。
- [scripts/check_paths.ps1](scripts/check_paths.ps1) —— 路径体检脚本：逐条 Test-Path 台账中的关键路径，输出存在/失效状态，用于环境排查和回写前核对。
