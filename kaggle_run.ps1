<#
.SYNOPSIS
Helper script to manage Kaggle CLI verification and remote GPU kernel runs for HiFlow-ACP.

.EXAMPLE
.\kaggle_run.ps1 -Action check
.\kaggle_run.ps1 -Action push
.\kaggle_run.ps1 -Action push -Accelerator NvidiaTeslaT4
.\kaggle_run.ps1 -Action status
.\kaggle_run.ps1 -Action output
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [ValidateSet("push", "status", "output", "check")]
    [string]$Action = "status",

    [Parameter(Mandatory = $false)]
    [string]$KernelDir = "",

    [Parameter(Mandatory = $false)]
    [string]$OutDir = "",

    [Parameter(Mandatory = $false)]
    [string]$Accelerator = ""
)

$ErrorActionPreference = "Stop"

function Get-KaggleExe {
    $anacondaKaggle = "C:\Users\Ali\anaconda3\Scripts\kaggle.exe"
    if (Test-Path $anacondaKaggle) {
        return $anacondaKaggle
    }
    $cmd = Get-Command kaggle -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    throw "Kaggle CLI executable not found in C:\Users\Ali\anaconda3\Scripts or PATH."
}

function Get-KernelId {
    param([string]$Dir)
    $metaPath = Join-Path $Dir "kernel-metadata.json"
    if (-not (Test-Path $metaPath)) {
        throw "kernel-metadata.json not found at: $metaPath"
    }
    $meta = Get-Content -Raw -Path $metaPath -Encoding UTF8 | ConvertFrom-Json
    if (-not $meta.id) {
        throw "Missing 'id' field in $metaPath"
    }
    return [string]$meta.id
}

$kaggleExe = Get-KaggleExe
$scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
if ([string]::IsNullOrWhiteSpace($KernelDir)) {
    $KernelDir = Join-Path $scriptDir "kaggle_gpu"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $KernelDir "output"
}

switch ($Action) {
    "check" {
        & $kaggleExe --version
        & $kaggleExe config view
        & $kaggleExe competitions list
    }
    "push" {
        $pushArgs = @("kernels", "push", "-p", $KernelDir)
        if (-not [string]::IsNullOrWhiteSpace($Accelerator)) {
            $pushArgs += @("--accelerator", $Accelerator)
        }
        & $kaggleExe @pushArgs
    }
    "status" {
        $kernelId = Get-KernelId -Dir $KernelDir
        & $kaggleExe kernels status $kernelId
    }
    "output" {
        $kernelId = Get-KernelId -Dir $KernelDir
        if (-not (Test-Path $OutDir)) {
            New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
        }
        & $kaggleExe kernels output $kernelId -p $OutDir
    }
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
