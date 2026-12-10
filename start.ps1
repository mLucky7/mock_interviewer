$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtime = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $runtime) -or !(Test-Path 'frontend/dist/index.html')) {
    throw 'Run setup.ps1 once before starting the pilot.'
}
& $runtime -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
exit $LASTEXITCODE
