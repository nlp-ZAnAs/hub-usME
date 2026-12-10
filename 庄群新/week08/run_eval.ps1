# week08 · 评测三件套（用已有 checkpoint，不训练）
# 用法：.\run_eval.ps1
#   1) compare_methods   —— 三路 BERT 在同一 val 上重评 + 柱状图
#   2) eval_same_subset  —— 固定 seed 的 200 条同口径复评
#   3) analyze_badcases  —— FP/FN × 高置信/临界 四格归类
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\Corey1016\.conda\envs\py312\python.exe'
Set-Location (Join-Path $PSScriptRoot 'code')

Write-Host "== 1/3 三路同 val 对比 ==" -ForegroundColor Cyan
& $py -X utf8 eval/compare_methods.py

Write-Host "`n== 2/3 同批 200 条复评 ==" -ForegroundColor Cyan
& $py -X utf8 eval/eval_same_subset.py --n_samples 200 --seed 42

Write-Host "`n== 3/3 Bad case ==" -ForegroundColor Cyan
& $py -X utf8 eval/analyze_badcases.py

Write-Host "`n完成。图在 code\outputs\figures\，指标在 code\outputs\logs\" -ForegroundColor Green
