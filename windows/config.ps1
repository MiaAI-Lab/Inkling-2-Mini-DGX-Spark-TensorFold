# Shared settings for windows\*.ps1. The pins (TensorFold commit, model and drafter revisions, SHA-256s) are read from
# scripts/config.sh and scripts/fetch.sh, so the Windows scripts follow the Linux recipe. Everything else is a
# parameter of the script that uses it.

$Recipe = Split-Path $PSScriptRoot -Parent
$Work = Join-Path $Recipe 'work'   # build tree, logs, pid file (gitignored)

# KEY="${KEY:-value}" lines -> $Pins.KEY. The last one wins: SHARD_SHA256's upstream value (RERISKED=0) comes last.
$Pins = @{}
foreach ($line in Get-Content (Join-Path $Recipe 'scripts\config.sh')) {
    if ($line -match '^\s*([A-Z0-9_]+)="\$\{\1:-([^}"]*)\}"') { $Pins[$Matches[1]] = $Matches[2] }
}
$fetch = Get-Content (Join-Path $Recipe 'scripts\fetch.sh') -Raw
if ($fetch -match 'HF_REVISION:-([0-9a-f]{40})') { $Pins.HF_REVISION = $Matches[1] }
foreach ($k in 'TF_REPO', 'TF_REF', 'SHARD_SHA256', 'MTP_SHA256', 'DRAFTER_REPO', 'DRAFTER_REV', 'DRAFTER_SHA256', 'HF_REVISION') {
    if (-not $Pins[$k]) { throw "could not read $k from scripts\config.sh or scripts\fetch.sh" }
}

$Server = Join-Path $Work 'tensorfold\native\bin\tensorfold-native.exe'
New-Item -ItemType Directory -Force $Work | Out-Null
