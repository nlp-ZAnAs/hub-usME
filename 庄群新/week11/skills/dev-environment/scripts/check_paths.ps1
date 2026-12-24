# check_paths.ps1 —— dev-environment 台账路径体检
# 逐条 Test-Path 台账中的关键路径，输出 OK / MISSING。
# 用法：pwsh -File check_paths.ps1
# 有缺失路径时退出码为 1，全部存在为 0。

$paths = @(
    # JDK / JBR
    @("JDK17 (JAVA_HOME)", "C:\Program Files\Microsoft\jdk-17.0.19.10-hotspot"),
    @("JDK11 Microsoft",   "C:\Program Files\Microsoft\jdk-11.0.31.11-hotspot"),
    @("AS JBR",            "D:\Program Files\Android\Android Studio\jbr"),
    # Android SDK
    @("SDK root",          "D:\ASSDK"),
    @("adb",               "D:\ASSDK\platform-tools\adb.exe"),
    @("sdkmanager",         "D:\ASSDK\cmdline-tools\latest\bin\sdkmanager.bat"),
    @("emulator",          "D:\ASSDK\emulator\emulator.exe"),
    @("SDK platforms",      "D:\ASSDK\platforms\android-35"),
    # 构建工具
    @("Gradle 8.13",       "D:\Doubao\gradle-8.13\bin\gradle.bat"),
    @("Maven",             "D:\apache-maven-3.9.11\bin\mvn.cmd"),
    @("Gradle cache",       "C:\Users\Corey1016\.gradle"),
    # 运行时
    @("Python py312",      "C:\Users\Corey1016\.conda\envs\py312\python.exe"),
    @("miniconda3",        "D:\miniconda3\python.exe"),
    @("Node system",       "C:\Program Files\nodejs\node.exe"),
    # 版本控制
    @("Git",               "C:\Program Files\Git\cmd\git.exe"),
    # IDE
    @("Android Studio",    "D:\Program Files\Android\Android Studio\bin\studio64.exe"),
    # 其他
    @("CMake system",      "C:\Program Files\CMake\bin\cmake.exe"),
    @("7-Zip",             "C:\Program Files\7-Zip\7z.exe"),
    # 模型 / 工作目录
    @("Embedding model",   "D:\BaiduNetdiskDownload\Qwen3-Embedding-0.6B"),
    @("Demo project",      "D:\Doubao\testCode")
)

$missing = 0
foreach ($item in $paths) {
    $name = $item[0]
    $p    = $item[1]
    if (Test-Path -LiteralPath $p) {
        Write-Output ("OK      {0,-20} {1}" -f $name, $p)
    } else {
        Write-Output ("MISSING {0,-20} {1}" -f $name, $p)
        $missing++
    }
}

Write-Output ""
if ($missing -gt 0) {
    Write-Output "体检完成：$missing 条路径失效，请重新定位并回写 references/toolchain.md。"
    exit 1
}
Write-Output "体检完成：全部 $($paths.Count) 条关键路径存在。"
exit 0
