$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PythonCommand = Get-Command python -ErrorAction SilentlyContinue

if (-not $PythonCommand) {
    Write-Host "[FAIL] Python executable was not found."
    exit 1
}

$PythonExe = $PythonCommand.Source

Write-Host "Using Python:"
Write-Host $PythonExe
Write-Host ""

& $PythonExe ".\scripts\00_environment_check.py"

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

exit 0
