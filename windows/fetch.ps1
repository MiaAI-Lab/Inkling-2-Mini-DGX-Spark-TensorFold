# Downloads the pinned checkpoint (or with -Drafter the DFlash2 draft model) with curl, resumable, then checks the
# weights against their SHA-256 from scripts/config.sh. Safe to run again: finished, verified files are skipped.
#
#   .\windows\fetch.ps1                                  checkpoint into $HOME\models\hf\Inkling-2-Mini
#   .\windows\fetch.ps1 -Drafter                         draft model into $HOME\models\hf\Inkling-2-Mini-DFlash2
#   .\windows\fetch.ps1 -Dir D:\models\Inkling-2-Mini     somewhere else (pass the same folder to start.ps1 -Model)
param([switch]$Drafter, [string]$Dir = '')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"

if ($Drafter) {
    $repo = $Pins.DRAFTER_REPO; $rev = $Pins.DRAFTER_REV
    if (-not $Dir) { $Dir = "$HOME\models\hf\Inkling-2-Mini-DFlash2" }
    $files = 'config.json', 'README.md', 'model.safetensors'
    $sums = @{ 'model.safetensors' = $Pins.DRAFTER_SHA256 }
} else {
    $repo = 'thinkingmachines/Inkling-2-Mini'; $rev = $Pins.HF_REVISION
    if (-not $Dir) { $Dir = "$HOME\models\hf\Inkling-2-Mini" }
    $files = 'config.json', 'generation_config.json', 'hf_quant_config.json', 'chat_template.jinja', 'processor_config.json',
        'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'tiktoken/tokenizer.model',
        'model.safetensors.index.json', 'README.md', 'mtp.safetensors', 'model-00001-of-00001.safetensors'
    $sums = @{ 'model-00001-of-00001.safetensors' = $Pins.SHARD_SHA256; 'mtp.safetensors' = $Pins.MTP_SHA256 }
}
$auth = @(); if ($env:HF_TOKEN) { $auth = @('-H', "Authorization: Bearer $env:HF_TOKEN") }

foreach ($f in $files) {
    $path = Join-Path $Dir $f
    New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
    $ok = $path + '.sha256-ok'
    if ((Test-Path $ok) -and (Get-Content $ok) -eq "$((Get-Item $path).Length) $((Get-Item $path).LastWriteTimeUtc.Ticks)") { continue }
    "fetching $f"
    curl.exe -fL --retry 5 --retry-delay 5 -C - @auth -o $path "https://huggingface.co/$repo/resolve/$rev/$f"
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 33) { throw "could not fetch $f from $repo@$($rev.Substring(0, 12)) (curl $LASTEXITCODE)" }
    if ($sums.ContainsKey($f)) {
        "checking $f (SHA-256)"
        if ((Get-FileHash $path -Algorithm SHA256).Hash.ToLower() -ne $sums[$f]) { throw "$f does not match its pinned SHA-256; delete it and run again" }
        "$((Get-Item $path).Length) $((Get-Item $path).LastWriteTimeUtc.Ticks)" | Set-Content $ok
    }
}
"$repo@$($rev.Substring(0, 12)) is in $Dir"
