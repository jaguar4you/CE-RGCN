$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "============================================================"
Write-Host "CE-RGCN 11-Model Integrated Statistics Reproduction"
Write-Host "============================================================"

$PythonExe = (Get-Command python -ErrorAction Stop).Source

$OutputRoot = "results/recomputed_integrated_statistics"

if (Test-Path $OutputRoot) {
    Remove-Item $OutputRoot -Recurse -Force
}

Write-Host "Output: $OutputRoot"
Write-Host ""

& $PythonExe `
    ".\src\25_nbfnet_integrated_statistics.py" `
    "--project-root" "." `
    "--out" $OutputRoot `
    "--bootstrap" 100000

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "11-MODEL STATISTICS REPRODUCTION: FAIL"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "11-MODEL STATISTICS REPRODUCTION: PASS"
exit 0
