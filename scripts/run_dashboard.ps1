$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { throw 'Run .\scripts\setup_env.ps1 first' }
$env:PYTHONPATH = Join-Path $Root 'src'
Set-Location $Root
& $Py -m streamlit run (Join-Path $Root 'src\maze_robot\app\dashboard.py')
