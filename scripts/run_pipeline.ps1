# Runs the remaining GPU jobs one after another: wait for the seed-0 fine-tune, evaluate it, generate replies,
# then train and evaluate seeds 1 and 2. Idempotent (skips outputs that exist); -DryRun only prints the steps.
param(
    [int]$WaitForPid = 0,
    [int[]]$ExtraSeeds = @(1, 2),
    [switch]$SkipExtraSeeds,
    [switch]$DryRun
)
if ($SkipExtraSeeds) { $ExtraSeeds = @() }
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:HF_HOME = "E:\hf_cache"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"; $env:PYTHONPATH = "src"
$py = "E:\envs\emo-llm\Scripts\python.exe"
$log = Join-Path $root ".superpowers\pipeline.log"

function Step([string]$name, [string]$doneFile, [string[]]$pyArgs) {
    if ($doneFile -and (Test-Path $doneFile)) { "[skip] $name" | Tee-Object -FilePath $log -Append; return }
    "[run ] $name" | Tee-Object -FilePath $log -Append
    if ($DryRun) { return }
    # Windows PowerShell 5.1 turns native stderr lines into terminating errors under "Stop"; judge success by exit code.
    $ErrorActionPreference = "Continue"
    & $py @pyArgs *>> $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "step failed: $name (exit $code, see $log)" }
}

if ($WaitForPid -gt 0 -and -not $DryRun) { Wait-Process -Id $WaitForPid -ErrorAction SilentlyContinue }
Step "eval emotion seed0" "runs\qlora_r16_seed0\eval_emotion.json" @("-m", "emo.eval_emotion", "runs\qlora_r16_seed0")
Step "replies base" "runs\replies_base.jsonl" @("-m", "emo.gen_replies", "--model", "base")
Step "replies tuned" "runs\replies_tuned.jsonl" @("-m", "emo.gen_replies", "--model", "tuned", "--run-dir", "runs\qlora_r16_seed0")
foreach ($s in $ExtraSeeds) {
    Step "train seed$s" "runs\qlora_r16_seed$s\adapter" @("-m", "emo.train_sft", "--seed", "$s")
    Step "eval emotion seed$s" "runs\qlora_r16_seed$s\eval_emotion.json" @("-m", "emo.eval_emotion", "runs\qlora_r16_seed$s")
}
"[done] pipeline" | Tee-Object -FilePath $log -Append
