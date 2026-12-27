# 本机 Android 构建版本栈（build-stack）

本机实测可编译通过的组合与已知坑。搭 Android/Kotlin 工程前先对照本表，避免在版本兼容上反复试错。

## 已验证成熟组合（compileSdk 35）

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| Android Gradle Plugin (AGP) | 8.13.2 | 配 Gradle 8.13 |
| Gradle | 8.13 | 本地发行版 `D:\Doubao\gradle-8.13\bin\gradle.bat`（不在 PATH） |
| Kotlin | 2.1.20 | 外置 `kotlin-android` 插件 |
| KSP | 2.1.20-1.0.32 | **必须与 Kotlin 基线严格对应**；版本号先查 Maven 元数据再写配置 |
| Hilt | 2.52；androidx.hilt 1.2.0 | hilt-navigation-compose / hilt-work / hilt-compiler 同 1.2.0 |
| Compose BOM | 2025.01.00 | UI/material3/foundation 不单独写版本 |
| Room | 2.6.1 | KSP 编译期生成 DAO |
| Lifecycle | 2.9.4 | viewmodel-ktx / runtime-ktx / runtime-compose |
| Navigation Compose | 2.8.5 | |
| Activity Compose | 1.10.1 | |
| DataStore | 1.1.1 | preferences |
| WorkManager | 2.10.0 | runtime-ktx |
| 协程 | 1.9.0 | kotlinx-coroutines-android |
| compileSdk / targetSdk | 35 / 35 | minSdk 26 |
| JDK | 17 | `C:\Program Files\Microsoft\jdk-17.0.19.10-hotspot` |

实例工程：`D:\Doubao\testCode`（JetpackDemo），可直接参考其 `build.gradle.kts`、`settings.gradle.kts`、`gradle.properties`。

## 编码要点（实测踩过）

- **KSP ↔ Kotlin 版本对齐**：KSP 版本前缀就是 Kotlin 版本，如 Kotlin 2.1.20 → KSP `2.1.20-1.0.32`；写错版本会报 `unexpected jvm signature V` 或注解处理器失效。
- **DataStore 委托写法**：必须在文件顶层用 `by preferencesDataStore(name = "...")` 委托到 `Context` 扩展属性，不能在函数内部当普通方法调用 `context.preferencesDataStore(...)`。
- **Navigation 嵌套路由**：`sealed class Dest { object Detail : Dest(...) }` 这种嵌套 object，import 要写外层 `Dest`，代码里用 `Dest.Detail.ARG_NOTE_ID`；直接 import 嵌套 object 会 Unresolved reference。
- **XML 主题 parent**：Compose 的 `androidx.compose.material3` 不含 XML 主题；`Theme.Material3.*.NoActionBar` 来自传统 `com.google.android.material` 库。未引入该库时，XML 主题 parent 用平台 `android:Theme.Material.Light.NoActionBar`。
- **kotlinOptions 弃用警告**：AGP 8.13 + Kotlin 2.1.20 下 `kotlinOptions { jvmTarget = "17" }` 可用但有弃用警告，不阻塞编译；后续可迁移到 `compilerOptions` DSL。

## 不要在本机追新的前沿栈（已踩坑记录）

AGP 9.x（9.5.2）+ Gradle 9.6 + Kotlin 2.3/2.2 这套在本机跑不通，原因：

1. **AGP 9.0 内置 Kotlin**：不再需要 `kotlin-android` 插件，保留会直接报错；迁移到内置 Kotlin 有一整套 DSL 改动。
2. **KSP 生成目录冲突**：内置 Kotlin 下 KSP 生成源码目录被 `kotlin.sourceSets` 收录会报错，需 `android.disallowKotlinSourceSets=false` 抑制（实验属性）。
3. **compileSdk 级别不够**：最新 androidx 依赖（activity / lifecycle-runtime-compose / compose ui·foundation）要求 compileSdk 36 甚至 37.1/37.2 minor 级别；本机成熟可用平台是 android-35，37.x 仅为尝试残留，minor 级别匹配困难。
4. **KSP 签名错误**：KSP 与 Kotlin/注解处理器版本错位时，KSP 任务报 `unexpected jvm signature V`。

结论：本机新 Android 工程一律沿用上面的 8.13 / 35 成熟栈；只有当本机补齐对应 SDK 平台、且明确需要 AGP 9 特性时，再单独评估升级。

## 环境排查顺序

1. 编译报「SDK 找不到 / compileSdk 不符」→ 核对 `local.properties` 的 `sdk.dir=D:/ASSDK` 与 `build.gradle.kts` 的 compileSdk。
2. 报 JDK 版本/字节码错误 → 核对 `gradle.properties` 的 `org.gradle.java.home` 指向 JDK 17。
3. 依赖解析失败 → 先查版本号是否在 Google Maven / Maven Central 存在（HEAD pom），再排查仓库配置。
4. 路径类问题 → 运行 `scripts/check_paths.ps1` 体检关键路径。
