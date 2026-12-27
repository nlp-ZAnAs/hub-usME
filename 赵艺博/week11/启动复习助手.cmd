@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "$p=(Get-Item 'D:\BaiduNetdiskDownload\Agent*\.asr\week11env\Scripts\python.exe' -ErrorAction SilentlyContinue | Select-Object -First 1).FullName; if(!(Test-Path $p)){$p='python'}; & $p -X utf8 webapp.py; exit $LASTEXITCODE"
if errorlevel 1 pause
