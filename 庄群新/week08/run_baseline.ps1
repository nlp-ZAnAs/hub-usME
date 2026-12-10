# week08 · 基线三条（不用 GPU，秒级）
# 用法：右键「使用 PowerShell 运行」，或
#   powershell -ExecutionPolicy Bypass -File .\run_baseline.ps1
$ErrorActionPreference = 'Stop'
$py  = 'C:\Users\Corey1016\.conda\envs\py312\python.exe'
$root = Join-Path $PSScriptRoot 'code'
Set-Location $root

Write-Host "== 1/3 编辑距离 + 字符 Jaccard ==" -ForegroundColor Cyan
& $py -X utf8 baseline/edit_distance.py

Write-Host "`n== 2/3 BM25 ==" -ForegroundColor Cyan
& $py -X utf8 baseline/bm25.py

Write-Host "`n== 3/3 TF-IDF + LinearSVC ==" -ForegroundColor Cyan
& $py -X utf8 baseline/tfidf_svm.py

Write-Host "`n三条基线完成，汇总在 code\outputs\logs\baseline_eval.json" -ForegroundColor Green
