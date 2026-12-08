$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "============================================================"
Write-Host "CE-RGCN Main-Result Statistics Reproduction"
Write-Host "============================================================"

$PythonExe = (Get-Command python -ErrorAction Stop).Source

$InputRoot = "results/final_main"
$OutputRoot = "results/recomputed_main_statistics"

if (-not (Test-Path $InputRoot)) {
    Write-Host "[FAIL] Missing input directory: $InputRoot"
    exit 1
}

if (Test-Path $OutputRoot) {
    Remove-Item $OutputRoot -Recurse -Force
}

Write-Host "Input : $InputRoot"
Write-Host "Output: $OutputRoot"
Write-Host ""

& $PythonExe `
    ".\src\aggregate_main.py" `
    "--main-root" $InputRoot `
    "--out" $OutputRoot

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "MAIN STATISTICS REPRODUCTION: FAIL"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "MAIN STATISTICS REPRODUCTION: PASS"
exit 0
