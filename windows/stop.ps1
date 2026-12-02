# Stops the server windows\start.ps1 started and frees its GPU memory.
. "$PSScriptRoot\config.ps1"
$pidFile = Join-Path $Work 'server.pid'
if (-not (Test-Path $pidFile)) { 'Not running.'; return }
$id = Get-Content $pidFile
$p = Get-Process -Id $id -ErrorAction SilentlyContinue
if ($p -and $p.ProcessName -eq 'tensorfold-native') { Stop-Process -Id $id; "Stopped (PID $id)." } else { 'Not running.' }
Remove-Item $pidFile
