# 本机开发工具台账（toolchain）

> 数据为实测登记（2026-12-23）。「PATH」列表示该目录是否已加入系统/用户 PATH；标注「不在 PATH」的工具，命令行必须写全路径。新增/升级工具后按 SKILL.md 规则回写本表。

## 目录

- [1. JDK / JBR](#1-jdk--jbr)
- [2. Android SDK](#2-android-sdk)
- [3. 构建工具：Gradle / Maven](#3-构建工具gradle--maven)
- [4. 语言运行时：conda / Python / Node](#4-语言运行时conda--python--node)
- [5. 版本控制：Git](#5-版本控制git)
- [6. IDE](#6-ide)
- [7. 其他工具](#7-其他工具)
- [8. 模型资源与工作目录](#8-模型资源与工作目录)
- [9. 已确认未安装](#9-已确认未安装)

---

## 1. JDK / JBR

| 名称 | 版本 | 路径（根目录） | PATH | 备注 |
| --- | --- | --- | --- | --- |
| Microsoft OpenJDK（当前默认） | 17.0.19 LTS | `C:\Program Files\Microsoft\jdk-17.0.19.10-hotspot` | 是（`bin` 在 PATH） | `JAVA_HOME` / `JDK_HOME` 指向此目录；`JRE_HOME` 指向其 `jre` 子目录；AGP 8.13 用 JDK 17 |
| Microsoft OpenJDK 11 | 11.0.31.11 | `C:\Program Files\Microsoft\jdk-11.0.31.11-hotspot` | 是（`bin` 在 PATH） | 备用旧版 JDK |
| Oracle JDK 11（旧） | 11.0.12 | `C:\Program Files\Java\jdk-11.0.12` | 否 | 遗留安装，一般不使用 |
| Android Studio JBR（JetBrains Runtime） | 21（AS 自带） | `D:\Program Files\Android\Android Studio\jbr` | 否 | 仅 AS 内部使用；命令行构建默认用上面的 JDK 17，不要混用 |

可执行文件：`java.exe` / `javac.exe` 在各 JDK 的 `bin` 下。

## 2. Android SDK

SDK 根目录环境变量 `ANDROID_HOME = D:\ASSDK`（即 `sdk.dir` 指向）。

| 组件 | 路径 | PATH | 备注 |
| --- | --- | --- | --- |
| SDK 根 | `D:\ASSDK` | — | 所有子组件的根 |
| platform-tools（adb） | `D:\ASSDK\platform-tools\adb.exe` | 是 | adb 版本 1.0.41 |
| cmdline-tools（sdkmanager） | `D:\ASSDK\cmdline-tools\latest\bin\sdkmanager.bat` | 否 | 安装/更新 SDK 平台、构建工具、NDK 时用全路径调用；需先设 `JAVA_HOME` |
| emulator（模拟器） | `D:\ASSDK\emulator\emulator.exe` | 否 | 以此为准；`D:\ASSDK\tools\emulator.exe` 是旧副本（体积更小），勿用 |
| system-images（模拟器镜像） | `D:\ASSDK\system-images` | — | 已有 android-25 / 26 / 29 / 30 / 36.1（google_apis, x86） |

### 2.1 build-tools（`D:\ASSDK\build-tools`）

已安装版本：`25.0.1`、`26.0.2`、`27.0.3`、`28.0.3`、`29.0.1`、`29.0.2`、`30.0.1`、`30.0.2`、`30.0.3`、`33.0.1`、`34.0.0`、`35.0.0`、`35.0.1`、`36.0.0`、`36.1.0`。
PATH 中当前挂的是 `34.0.0`；d8 位于 `build-tools\34.0.0\d8.bat`。构建需要其他版本时在工程 `build.gradle` 中指定，不要改全局 PATH。

### 2.2 platforms（`D:\ASSDK\platforms`）

已安装：`android-10`、`19`、`20`、`21`、`24`、`25`、`26`、`27`、`28`、`29`、`30`、`31`、`32`、`33`、`34`、`35`、`37.0`、`37.2`。
当前成熟工程用 `compileSdk/targetSdk 35`；37.x 为前沿尝试残留，新工程不要主动追新（原因见 build-stack.md）。

### 2.3 NDK（`D:\ASSDK\ndk`）

已安装：`20.0.5594570`、`21.1.6352462`、`21.4.7075529`、`22.1.7171670`、`25.1.8937393`、`25.2.9519653`、`28.0.12674087`。工程通过 `ndkVersion` 指定，按需选用。

### 2.4 SDK 内置 CMake（`D:\ASSDK\cmake`）

已安装：`3.10.2.4988404`、`3.18.1`、`3.22.1`、`3.6.4111459`。与系统 CMake（见第 7 节）区分：NDK/AGP 集成用 SDK 内版本。

## 3. 构建工具：Gradle / Maven

| 名称 | 版本 | 路径 | PATH | 备注 |
| --- | --- | --- | --- | --- |
| Gradle 发行版（本机构建用） | 8.13 | `D:\Doubao\gradle-8.13\bin\gradle.bat` | 否 | **新工程命令行构建统一用这个全路径**；配合 AGP 8.13.2 |
| Gradle 9.6.0（过程残留） | 9.6.0 | `D:\Doubao\gradle-9.6.0` | 否 | 前沿栈尝试产物，不要用于新工程 |
| Gradle wrapper 缓存 | 9.2.1 | `C:\Users\Corey1016\.gradle\wrapper\dists\gradle-9.2.1-bin` | — | wrapper 自动下载的发行版缓存 |
| Gradle 用户缓存 / 依赖仓库 | — | `C:\Users\Corey1016\.gradle` | — | 依赖缓存、wrapper 配置、gradle.properties 全局配置 |
| Apache Maven | 3.9.11 | `D:\apache-maven-3.9.11`（`bin\mvn.cmd`） | 是（`bin` 在 PATH；`MAVEN_HOME` 指向根） | 运行时绑定 JDK 17 |
| Maven 本地仓库 | — | `C:\Users\Corey1016\.m2\repository` | — | 依赖本地缓存 |

## 4. 语言运行时：conda / Python / Node

| 名称 | 版本 | 路径 | PATH | 备注 |
| --- | --- | --- | --- | --- |
| conda 环境 **py312（Python 唯一选用）** | Python 3.12.14 | `C:\Users\Corey1016\.conda\envs\py312\python.exe` | 否 | **跑 Python 脚本一律用此解释器全路径**；`.conda\envs` 下只有这一个环境 |
| miniconda3 根 / base | Python 3.12.7 | `D:\miniconda3`（`python.exe`；conda: `Library\bin\conda.bat`） | 是（`Library\bin`、`Scripts`、根 在 PATH） | base 环境按约定为空，**不要用 base python**；`conda` 命令可用 |
| Node.js（系统安装） | v24.14.0 | `C:\Program Files\nodejs\node.exe`（npm 同目录） | 是 | 注意：沙箱运行时内置的 node/python 会在 PATH 前置命中；需要系统 Node 时写此全路径 |
| 沙箱运行时 Node/Python | 随运行时 | `C:\Users\Corey1016\AppData\Local\Doubao\User Data\sandbox_runtime\bases\443d029cf52a32ab98529bf54f395ce1\`（`node\node.exe`、`python\python.exe`） | 是（前置） | 仅沙箱自用，不作为开发环境依赖 |

## 5. 版本控制：Git

| 名称 | 版本 | 路径 | PATH | 备注 |
| --- | --- | --- | --- | --- |
| Git for Windows | 2.33.0.windows.2 | `C:\Program Files\Git\cmd\git.exe` | 是 | 若在新会话中 `git` 未命中（不在 PATH），直接写此全路径，不要反复重试 |
| TortoiseGit | — | `C:\Program Files\TortoiseGit\bin`（`TortoiseGitProc.exe`） | 是 | 图形化 Git 客户端 |

## 6. IDE

| 名称 | 版本 | 路径 | 备注 |
| --- | --- | --- | --- |
| Android Studio | AI-243.26053.27.2432.13536105（2024.3） | `D:\Program Files\Android\Android Studio` | 内置 JBR 见第 1 节；打开工程用其 `bin\studio64.exe` |
| PyCharm Community | 2022.3.3 | `D:\Program Files\JetBrains\PyCharm Community Edition 2022.3.3` | **残留安装：目录下只剩 `plugins`，启动器缺失，不可正常启动**；需要 Python IDE 时先重新安装 |

## 7. 其他工具

| 名称 | 版本 | 路径 | PATH | 备注 |
| --- | --- | --- | --- | --- |
| CMake（系统安装） | 3.26.0-rc1 | `C:\Program Files\CMake\bin\cmake.exe` | 是 | 通用 CMake；Android NDK 构建优先用 SDK 内置 CMake（2.4 节） |
| 7-Zip | — | `C:\Program Files\7-Zip\7z.exe` | 否 | 压缩/解压 |

## 8. 模型资源与工作目录

| 名称 | 路径 | 备注 |
| --- | --- | --- |
| Qwen3-Embedding-0.6B 权重 | `D:\BaiduNetdiskDownload\Qwen3-Embedding-0.6B` | 环境变量 `QWEN3_EMBEDDING_PATH`；全局配置 `C:\Users\Corey1016\.config\models.json`；含 sentence-transformers 所需 config/modules/1_Pooling，直接加载，勿重新下载 |
| Android 示例工程 | `D:\Doubao\testCode` | 已验证可编译的 Jetpack Demo（AGP 8.13.2 / Kotlin 2.1.20） |
| 面试文档目录 | `D:\面试` | 面试笔记等 Word 文档存放处 |

## 9. 已确认未安装

- VS Code（`C:\Program Files\Microsoft VS Code` 不存在）
- Docker Desktop（默认路径不存在）
- 除 PyCharm 残留目录外的其他 JetBrains IDE
- Kotlin 编译器 / KSP 独立命令行（随 Gradle 插件在依赖缓存中，无全局可执行文件）

> 回写提醒：在第 1–7 节追加新工具时，补齐「版本、全路径、PATH 状态、备注」四项；若某工具被卸载，删除对应条目并在本节注明。
