$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Run-Checked($command, [string[]]$arguments) {
    & $command @arguments
    if ($LASTEXITCODE -ne 0) { throw "Setup failed while running $command (exit $LASTEXITCODE)." }
}
if (!(Test-Path '.venv\Scripts\python.exe')) { Run-Checked python @('-m','venv','.venv') }
$runtime = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
Run-Checked $runtime @('-m','pip','install','-r','tests/requirements.txt')
Run-Checked npm.cmd @('ci','--prefix','frontend','--no-fund')
Run-Checked npm.cmd @('run','build','--prefix','frontend')
if (!(Test-Path "$env:ProgramFiles\Google\Chrome\Application\chrome.exe")) {
    Run-Checked $runtime @('-m','playwright','install','chromium')
}
Write-Host 'Ready. Run .\start.ps1 and open http://127.0.0.1:8000.'
