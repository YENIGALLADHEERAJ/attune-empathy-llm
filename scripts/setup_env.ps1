# Creates the project venv on E: and installs a CUDA 12.8 PyTorch (needed for RTX 50-series / Blackwell).
# Idempotent: re-running skips what already exists. Use -DryRun to only print the steps.
param(
    [string]$VenvPath = "E:\envs\emo-llm",
    [string]$HfHome = "E:\hf_cache",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu128",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $VenvPath "Scripts\python.exe"

function Step($msg, [scriptblock]$action) {
    Write-Host "[setup] $msg"
    if (-not $DryRun) { & $action }
}

Step "create venv at $VenvPath" {
    if (-not (Test-Path $py)) { py -3.11 -m venv $VenvPath } else { Write-Host "  exists, skipping" }
}
Step "set HF_HOME=$HfHome (user scope)" {
    New-Item -ItemType Directory -Force $HfHome | Out-Null
    [Environment]::SetEnvironmentVariable("HF_HOME", $HfHome, "User")
}
Step "install PyTorch from $TorchIndex" {
    & $py -m pip install --upgrade pip
    & $py -m pip install torch --index-url $TorchIndex
    if ($LASTEXITCODE -ne 0) { throw "torch install failed" }
}
Step "install requirements.txt" {
    & $py -m pip install -r (Join-Path $root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "requirements install failed" }
}
Write-Host "[setup] done"
