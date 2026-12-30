<#
.SYNOPSIS
    Portable CE-RGCN experiment launcher.

.DESCRIPTION
    Runs the internal utility self-test by default.
    Use -Run to execute the full experiment.

    Full execution requires the relevant trained checkpoints.
    Archived results are not overwritten.

.EXAMPLE
    .\scripts\06_nbfnet_tie_audit.ps1

.EXAMPLE
    .\scripts\06_nbfnet_tie_audit.ps1 -Run -Device cuda
#>

[CmdletBinding()]
param(
    [string]$Python = "python",

    [string]$DataRoot = "",

    [string]$ResultsDir = "",

    [string]$OutputDir = "",

    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",

    [ValidateRange(1, 2147483647)]
    [int]$Bootstrap = 100000,

    [int]$BootstrapSeed = 20261218,

    [switch]$Run
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $Root "src\24_nbfnet_realistic_tie_audit_v2.py"

if (!$DataRoot) {
    $DataRoot = Join-Path $Root "data"
}

if (!$ResultsDir) {
    $ResultsDir = Join-Path $Root "results"
}

if (!$OutputDir) {
    $OutputDir = Join-Path $Root "recomputed_results\nbfnet_realistic_tie_audit"
}

$DataRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataRoot)
$ResultsDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ResultsDir)
$OutputDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)

$PythonCommand = Get-Command $Python -ErrorAction Stop
$PythonExe = $PythonCommand.Source

if (!(Test-Path $Source -PathType Leaf)) {
    throw "Python source not found: $Source"
}

Push-Location $Root

try {

    Write-Host "============================================================"
    Write-Host "CE-RGCN PUBLIC EXPERIMENT LAUNCHER"
    Write-Host "Source: 24_nbfnet_realistic_tie_audit_v2.py"
    Write-Host "============================================================"

    & $PythonExe $Source --self-test

    if ($LASTEXITCODE -ne 0) {
        throw "Internal utility self-test failed."
    }

    Write-Host "[PASS] Internal utility self-test"

    if (!$Run) {

        Write-Host "Self-test only. No full experiment executed."
        Write-Host "Use -Run to execute the full experiment."

        return
    }

    if (!(Test-Path $DataRoot -PathType Container)) {
        throw "Dataset directory not found: $DataRoot"
    }

    if (!(Test-Path $ResultsDir -PathType Container)) {
        throw "Training results directory not found: $ResultsDir"
    }

    $ArchivedRoot = [System.IO.Path]::GetFullPath(
        (Join-Path $Root "results")
    ).TrimEnd([char]92, [char]47)

    $OutputFull = [System.IO.Path]::GetFullPath(
        $OutputDir
    ).TrimEnd([char]92, [char]47)

    if (
        $OutputFull.Equals(
            $ArchivedRoot,
            [System.StringComparison]::OrdinalIgnoreCase
        ) -or
        $OutputFull.StartsWith(
            $ArchivedRoot + [System.IO.Path]::DirectorySeparatorChar,
            [System.StringComparison]::OrdinalIgnoreCase
        )
    ) {
        throw "Output directory must not be inside archived results."
    }

    if (Test-Path $OutputDir) {
        throw "Output directory already exists: $OutputDir"
    }

    $RunArgs = @(
        $Source,
        "--data-root", $DataRoot,
        "--results-dir", $ResultsDir,
        "--out", $OutputDir,
        "--device", $Device,
        "--bootstrap", "$Bootstrap",
        "--bootstrap-seed", "$BootstrapSeed"
    )

    $Repo = Join-Path $Root "third_party\NBFNet-PyG"

    if (!(Test-Path $Repo -PathType Container)) {
        throw "Bundled NBFNet repository not found: $Repo"
    }

    $RunArgs += @("--repo", $Repo)

    Write-Host "Data root: $DataRoot"
    Write-Host "Training results: $ResultsDir"
    Write-Host "Output: $OutputDir"
    Write-Host "Device: $Device"

    & $PythonExe @RunArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Experiment execution failed."
    }

    Write-Host "[PASS] Experiment completed"

}
finally {
    Pop-Location
}
