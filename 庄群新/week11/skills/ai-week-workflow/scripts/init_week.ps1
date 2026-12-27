# 新建某一周的作业目录并完成环境适配（阶段 2 的骨架）
# 用法：
#   .\init_week.ps1 -Week 09 -Course "week9-xxx"           # 真正创建
#   .\init_week.ps1 -Week 09 -Course "week9-xxx" -DryRun   # 只看计划
param(
  [Parameter(Mandatory = $true)][string]$Week,
  [Parameter(Mandatory = $true)][string]$Course,
  [string]$Root = 'D:\BaiduNetdiskDownload',
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'

$hwName     = 'week' + $Week.PadLeft(2, '0')
$coursePath = Join-Path $Root $Course
$hw         = Join-Path $Root "AILearningSpace\Python\hub-usME\庄群新\$hwName"
$modelSrc   = Join-Path $Root 'week4-语言模型\bert-base-chinese'
$modelDst   = Join-Path $hw 'pretrain_models\bert-base-chinese'
$skillRoot  = Split-Path $PSScriptRoot -Parent
# 兼容：本 skill 可能被复制到 user_skills 目录；若 assets 不在本 skill 下，
# 回退查找 D:\BaiduNetdiskDownload\.skills\ai-week-workflow（原始位置）。
$assetSrc = Join-Path $skillRoot 'assets\check_env.py'
if (-not (Test-Path -LiteralPath $assetSrc)) {
  $fallback = 'D:\BaiduNetdiskDownload\.skills\ai-week-workflow\assets\check_env.py'
  if (Test-Path -LiteralPath $fallback) { $assetSrc = $fallback }
}

function Say($msg) { Write-Host $msg }
function Step($desc, [scriptblock]$action) {
  if ($DryRun) { Say "[dry] $desc" } else { Say "[run] $desc"; & $action }
}

Say "课件：$coursePath"
Say "作业：$hw"
if (-not (Test-Path -LiteralPath $coursePath)) { throw "课件目录不存在：$coursePath" }
if (-not (Test-Path -LiteralPath $hw) -and -not $DryRun) {
  New-Item -ItemType Directory -Path $hw -Force | Out-Null
}

# 1) 复制课件 code（如果这一周有）
$codeSrc = Join-Path $coursePath 'code'
if (Test-Path -LiteralPath $codeSrc) {
  Step '复制课件 code → 作业目录（跳过 __pycache__）' {
    robocopy $codeSrc (Join-Path $hw 'code') /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
  }
  # 2) 清空老师自带的产物，避免和自己的结果混淆
  Step '清空 outputs/logs、figures、checkpoints（保留 logs/README.md）' {
    foreach ($sub in 'logs', 'figures', 'checkpoints') {
      $d = Join-Path $hw "code\outputs\$sub"
      if (Test-Path -LiteralPath $d) {
        Get-ChildItem -LiteralPath $d -File |
          Where-Object { -not ($sub -eq 'logs' -and $_.Name -eq 'README.md') } |
          Remove-Item -Force
      }
    }
  }
} else {
  Say "[skip] 课件里没有 code/ 目录"
}

# 3) 硬链接本地 BERT（不复制 393 MB）
if (Test-Path -LiteralPath $modelSrc) {
  Step '硬链接 pretrain_models/bert-base-chinese' {
    New-Item -ItemType Directory -Path $modelDst -Force | Out-Null
    foreach ($f in 'config.json', 'pytorch_model.bin', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt') {
      $src = Join-Path $modelSrc $f
      if (Test-Path -LiteralPath $src) {
        New-Item -ItemType HardLink -Path (Join-Path $modelDst $f) -Target $src -Force | Out-Null
      }
    }
  }
} else {
  Say "[warn] 找不到本地权重：$modelSrc"
}

# 4) 放一份环境自检脚本
Step '复制 check_env.py' {
  Copy-Item -LiteralPath $assetSrc -Destination (Join-Path $hw 'check_env.py') -Force
}

Say ''
Say '下一步（按顺序）：'
Say "  1) & 'C:\Users\Corey1016\.conda\envs\py312\python.exe' -X utf8 `"$hw\check_env.py`""
Say "  2) 写 run_baseline.ps1 / run_train.ps1 / run_eval.ps1（可参照上周）"
Say "  3) 跑词面基线，确认能否逐位复现课件数字"
Say "  4) 写 README.md 与 code\README_LOCAL.md（方法清单 + 改了什么 + 命令）"
