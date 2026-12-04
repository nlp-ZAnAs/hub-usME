# run_night.ps1 —— 夜间训练守护：等 Bi-Cosine 结束后，串行跑 Triplet 和 Cross
#
# 用法（在 PowerShell 里，cd 到 code 目录后）：
#   powershell -ExecutionPolicy Bypass -File run_night.ps1
# 或者直接在当前窗口：
#   .\run_night.ps1        （若提示脚本被禁止，用上面那条 -ExecutionPolicy Bypass）
#
# 行为：
#   1. 等 outputs/logs/biencoder_cosine_roberta_lcqmc_train.json 出现且 finished=true
#   2. 启动 Bi-Triplet，等它的 train.json finished=true
#   3. 启动 Cross，等它的 train.json finished=true
#   4. 任一路失败（超时/报错）都写进夜间日志，然后跳过、继续下一路（不中断）
#   5. 全程写 outputs/logs/night_run_<时间戳>.log，明早直接看
#
# 重要：脚本一旦启动就脱离本对话，靠它自己接力。当前 Bi-Cosine 窗口别关，让它自然跑完。
#       机器不能休眠（休眠会中断训练）。

$ErrorActionPreference = "Continue"

$PY       = "E:/AI_ProjectDemo/.venv/Scripts/python.exe"
$LOGDIR   = "outputs/logs"
$TAG      = "roberta_lcqmc"
$TIMEOUT_H = 8          # 单路最长等待小时数，超时判定失败并跳过（防死等）
$POLL_SEC  = 60         # 轮询间隔（秒）

Set-Location "E:/AI_ProjectDemo/week8-文本匹配/code"
$env:OMP_NUM_THREADS = "8"

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$nightLog = Join-Path $LOGDIR "night_run_$stamp.log"
New-Item -ItemType Directory -Force $LOGDIR | Out-Null

function Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $nightLog -Value $line -Encoding UTF8
}

function Test-Finished([string]$method) {
    # 完成标志：train.json 存在 且 finished==true（不是只看 console.log 有"训练完成"——
    # 那行在 finalize() 移除 tee 之后打印，根本不进 log）
    $f = Join-Path $LOGDIR "${method}_train.json"
    if (-not (Test-Path $f)) { return $false }
    try {
        $j = Get-Content $f -Raw -Encoding UTF8 | ConvertFrom-Json
        return [bool]$j.finished
    } catch {
        return $false
    }
}

function Wait-ForStage([string]$method, [string]$label, [scriptblock]$launcher) {
    if (Test-Finished $method) {
        Log "$label 已完成（检测到 finished=true），跳过启动。"
        return $true
    }
    Log "$label 开始启动..."
    try {
        & $launcher
        $ec = $LASTEXITCODE
        if ($ec -ne 0) {
            Log "$label 进程退出码=$ec（非0），记为失败，继续下一路。"
            return $false
        }
    } catch {
        Log "$label 启动异常: $($_.Exception.Message)，继续下一路。"
        return $false
    }

    # 已启动，等 train.json 的 finished=true；超时则判定失败跳过
    $deadline = (Get-Date).AddHours($TIMEOUT_H)
    while ((Get-Date) -lt $deadline) {
        if (Test-Finished $method) {
            Log "$label 完成（finished=true）。"
            return $true
        }
        Start-Sleep -Seconds $POLL_SEC
    }
    Log "$label 等待超过 $TIMEOUT_H 小时仍未 finished，判定失败，继续下一路。"
    return $false
}

Log "========== 夜间训练守护启动 =========="
Log "当前 Bi-Cosine 由你的窗口运行，脚本只检测其完成，不会重启它。"

# ── 阶段 0：等当前 Bi-Cosine 完成 ──────────────────────────────────────
$cosMethod = "biencoder_cosine_$TAG"
Log "等待 $cosMethod 完成（每 $POLL_SEC 秒检测一次 finished 标志）..."
$deadline = (Get-Date).AddHours($TIMEOUT_H)
while ((Get-Date) -lt $deadline) {
    if (Test-Finished $cosMethod) {
        Log "Bi-Cosine 已完成，开始接力。"
        break
    }
    Start-Sleep -Seconds $POLL_SEC
}
if (-not (Test-Finished $cosMethod)) {
    Log "Bi-Cosine 等待超时（$TIMEOUT_H 小时），按'失败跳过'策略继续下一路。"
}

# ── 阶段 1：Bi-Triplet ─────────────────────────────────────────────────
$tripletMethod = "biencoder_triplet_$TAG"
Wait-ForStage $tripletMethod "Bi-Triplet" {
    & $PY biencoder/train.py --data_dir data/lcqmc --bert_path pretrain_models/chinese-roberta-wwm-ext --loss triplet --epochs 3 --batch_size 16 --num_hidden_layers 4 --seed 42 --tag $TAG
}

# ── 阶段 2：Cross ──────────────────────────────────────────────────────
$crossMethod = "crossencoder_$TAG"
Wait-ForStage $crossMethod "Cross" {
    & $PY crossencoder/train.py --data_dir data/lcqmc --bert_path pretrain_models/chinese-roberta-wwm-ext --epochs 3 --batch_size 16 --num_hidden_layers 4 --seed 42 --tag $TAG
}

Log "========== 夜间训练守护结束 =========="
Log "明早检查：outputs/logs/night_run_$stamp.log 与三个 *_${TAG}_train.json 的 finished 字段。"
