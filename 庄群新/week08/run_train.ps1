# week08 · 训练三种 BERT 方案（GPU，4 层 BERT，约 9~14 分钟/次）
# 用法：
#   .\run_train.ps1 cosine      # BiEncoder + CosineEmbeddingLoss
#   .\run_train.ps1 triplet     # BiEncoder + TripletLoss
#   .\run_train.ps1 cross       # CrossEncoder
#   .\run_train.ps1 cosine -Epochs 1 -BatchSize 16   # 显存紧张/先冒烟
param(
  [Parameter(Mandatory = $true)]
  [ValidateSet('cosine', 'triplet', 'cross')]
  [string]$Method,
  [int]$Epochs = 3,
  [int]$BatchSize = 32,
  [int]$Layers = 4,
  [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\Corey1016\.conda\envs\py312\python.exe'
Set-Location (Join-Path $PSScriptRoot 'code')

$common = @('--epochs', $Epochs, '--num_hidden_layers', $Layers,
            '--batch_size', $BatchSize, '--seed', $Seed, '--log_every', 50)

switch ($Method) {
  'cosine'  { & $py -X utf8 biencoder/train.py --loss cosine  @common }
  'triplet' { & $py -X utf8 biencoder/train.py --loss triplet @common }
  'cross'   { & $py -X utf8 crossencoder/train.py @common }
}

Write-Host "`n完成。三件套在 code\outputs\logs\，checkpoint 在 code\outputs\checkpoints\" -ForegroundColor Green
