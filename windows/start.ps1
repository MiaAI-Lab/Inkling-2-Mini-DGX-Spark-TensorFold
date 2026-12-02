# Starts tensorfold-native.exe (windows\build.ps1) natively on Windows: Inkling 2 Mini with the DFlash2 drafter, fp8
# KV cache, native CUDA vision (PNG; JPEG with turbojpeg.dll in work\tensorfold\native\lib) and the recipe's
# TF_INKLING2_* defaults. Waits until /health answers. Log: work\server.log. Stop: .\windows\stop.ps1
#
# The defaults are sized for a 64 GB RTX Spark N1X laptop (~40 GB for the GPU, some of it the display's): weights with
# DFlash2 take ~27 GiB, each stream's fp8 window ~1 GiB at 32k tokens (scripts/config.sh's kv_gib). Raise -Parallel or
# -Context when nvidia-smi shows room.
#
#   .\windows\start.ps1
#   .\windows\start.ps1 -Model C:\models\Inkling-2-Mini -Drafter C:\models\Inkling-2-Mini-DFlash2
#   .\windows\start.ps1 -Parallel 4 -Context 65536 -- --reasoning-effort low      (after --: more serve arguments)
param(
    [string]$Model = "$HOME\models\hf\Inkling-2-Mini",
    [string]$Drafter = "$HOME\models\hf\Inkling-2-Mini-DFlash2",
    [ValidateSet('dflash2', 'dspark', 'off')][string]$Drafts = 'dflash2',
    [int]$Parallel = 2,
    [int]$Context = 32768,
    [int]$MaxTokens = 32768,
    [ValidateSet('fp8', 'bf16')][string]$KvCache = 'fp8',
    [string]$HostName = '127.0.0.1',
    [int]$Port = 8888,
    [string]$Name = 'Inkling-2-Mini',
    [switch]$NoVision,
    [Parameter(ValueFromRemainingArguments)][string[]]$Extra = @()
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"

$pidFile = Join-Path $Work 'server.pid'
if ((Test-Path $pidFile) -and (Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue)) {
    "Already running (PID $(Get-Content $pidFile)); .\windows\stop.ps1 first."; return
}
if (-not (Test-Path $Server)) { throw "no $Server yet: run .\windows\build.ps1" }
if (-not (Test-Path "$Model\model-00001-of-00001.safetensors")) { throw "no checkpoint in $Model (.\windows\fetch.ps1, or pass -Model)" }
if ($Drafts -eq 'dflash2' -and -not (Test-Path "$Drafter\model.safetensors")) {
    throw "no DFlash2 draft model in $Drafter (.\windows\fetch.ps1 -Drafter, or -Drafts dspark / off)"
}

# The recipe's defaults (scripts/config.sh); a value already set in this window wins.
$defaults = @{ TF_INKLING2_ATTN_FP8 = '1'; TF_INKLING2_PREFILL_TC = '1'; TF_INKLING2_ATTN_FP8_TC = '1'; HF_HUB_OFFLINE = '1' }
foreach ($k in $defaults.Keys) { if (-not (Test-Path "env:$k")) { Set-Item "env:$k" $defaults[$k] } }

$serveArgs = @('serve', "`"$Model`"", '--name', $Name, '--host', $HostName, '--port', $Port,
    '--context', $Context, '--parallel', $Parallel, '--max-tokens', $MaxTokens,
    '--temperature', '1.0', '--top-p', '1.0', '--top-k', '0', '--thinking')
switch ($Drafts) {
    'dflash2' { $serveArgs += @('--drafter', "`"$Drafter`"") }
    'dspark' { $serveArgs += @('--drafter', "`"$Model`"") }
    'off' { $serveArgs += '--no-drafts' }
}
if (-not $NoVision) {
    # --vision needs cuBLASLt (NVIDIA's libcublas redist, not part of the driver); without it the server exits at load
    $dirs = @((Split-Path $Server)) + ($env:PATH -split ';' | Where-Object { $_ })
    if ($dirs | Where-Object { Test-Path (Join-Path $_ 'cublasLt64_13.dll') }) { $serveArgs += '--vision' }
    else { 'No cublasLt64_13.dll on PATH: starting without --vision (text only). Add the CUDA 13 cuBLAS bin to PATH for images.' }
}
if ($KvCache -ne 'bf16') { $serveArgs += @('--kv-cache', $KvCache) }
$serveArgs += $Extra

$log = Join-Path $Work 'server.log'; $err = Join-Path $Work 'server.err.log'
$p = Start-Process $Server -ArgumentList $serveArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
$null = $p.Handle   # Windows PowerShell records ExitCode only for a process whose handle was taken
$p.Id | Set-Content $pidFile
"Starting (PID $($p.Id)): $Parallel x $Context tokens, $KvCache KV, drafts $Drafts. Loading..."

$deadline = (Get-Date).AddMinutes(15)
while ((Get-Date) -lt $deadline) {
    if ($p.HasExited) {
        "The server exited (code $($p.ExitCode)). Last log lines:"
        Get-Content $err, $log -Tail 20 -ErrorAction SilentlyContinue
        Remove-Item $pidFile -ErrorAction SilentlyContinue; exit 1
    }
    try { Invoke-RestMethod "http://${HostName}:$Port/health" -TimeoutSec 3 | Out-Null; "LIVE: http://${HostName}:$Port/v1  (model $Name)"; return }
    catch { Start-Sleep 5 }
}
"Not answering after 15 minutes; see $log and $err"
