param(
    [switch]$NoDeps,
    [switch]$WithDqn,
    [switch]$WithYolo
)
$ErrorActionPreference = 'Stop'
if ($NoDeps -and ($WithDqn -or $WithYolo)) { throw 'NoDeps cannot be combined with extras' }
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Launcher = if ($env:MAZE_PYTHON) { $env:MAZE_PYTHON } else { 'python' }
& $Launcher -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11+ required' }
& $Launcher -m venv (Join-Path $Root '.venv')
if ($LASTEXITCODE -ne 0) { throw 'Failed to create virtualenv' }
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$OldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $Root 'src'
    if (-not $NoDeps) {
        & $Py -m pip install -r (Join-Path $Root 'requirements.txt')
        if ($LASTEXITCODE -ne 0) { throw 'Failed to install simulator/dashboard dependencies' }
        & $Py -m pip install --no-deps -e $Root
        if ($LASTEXITCODE -ne 0) { throw 'Failed to install project in editable mode' }
        if ($WithDqn) {
            & $Py -m pip install -e "${Root}[dqn]"
            if ($LASTEXITCODE -ne 0) { throw 'Failed to install DQN extras' }
        }
        if ($WithYolo) {
            & $Py -m pip install -e "${Root}[yolo]"
            if ($LASTEXITCODE -ne 0) { throw 'Failed to install YOLO extras' }
        }
        & $Py -m maze_robot doctor
        if ($LASTEXITCODE -ne 0) { throw 'Dependency doctor failed' }
        & $Py -m pytest -q (Join-Path $Root 'tests')
        if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
    } else {
        Write-Host '[setup] NoDeps: only stdlib demo/test is available.'
        & $Py -m unittest discover -s (Join-Path $Root 'tests') -p 'test_maze.py' -v
        if ($LASTEXITCODE -ne 0) { throw 'Stdlib tests failed' }
    }
} finally { $env:PYTHONPATH = $OldPythonPath }
Write-Host 'Activate: .\.venv\Scripts\Activate.ps1'
Write-Host 'Dashboard: .\scripts\run_dashboard.ps1'
Write-Host 'Desktop simulator: python -m maze_robot sim --human'
