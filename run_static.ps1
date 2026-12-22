param(
    [string]$DataRoot = ""
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'

if (-not (Test-Path $Python)) {
    Write-Host 'Creating local Python environment...'
    py -3 -m venv (Join-Path $Root '.venv')
}

& $Python -m pip install -r (Join-Path $Root 'python\requirements.txt')

if ($DataRoot) {
    $env:FAKEDREAM_DATA_ROOT = $DataRoot
}
$env:PYTHONIOENCODING = 'utf-8'
& $Python (Join-Path $Root 'launch_static.py')
