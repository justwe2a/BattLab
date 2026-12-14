param([ValidateSet('start','stop','status')][string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$binary = Join-Path $projectRoot '.tools/qdrant/qdrant.exe'
$runtime = Join-Path $projectRoot '.tools/qdrant'
$pidFile = Join-Path $runtime 'service.pid'
$process = $null
if (Test-Path $pidFile) {
    $servicePid = [int](Get-Content $pidFile)
    $process = Get-Process -Id $servicePid -ErrorAction SilentlyContinue
    if ($process -and $process.Path -ne $binary) { $process = $null }
}
if ($Action -eq 'start' -and -not $process) {
    $config = Join-Path $projectRoot 'configs/qdrant.yaml'
    $process = Start-Process -FilePath $binary -ArgumentList @('--config-path', ('"' + $config + '"')) -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtime 'stdout.log') -RedirectStandardError (Join-Path $runtime 'stderr.log') -PassThru
    $process.Id | Set-Content $pidFile
    Start-Sleep -Seconds 2
}
if ($Action -eq 'stop') {
    if ($process) { Stop-Process -Id $process.Id; Remove-Item -LiteralPath $pidFile }
    Write-Output 'Qdrant stopped'; exit
}
if (-not $process -or $process.HasExited) { Write-Output 'Qdrant is not running'; exit 1 }
$health = Invoke-RestMethod 'http://127.0.0.1:6333/collections' -TimeoutSec 5
$process.Refresh()
[pscustomobject]@{ PID=$process.Id; RAM_MiB=[math]::Round($process.WorkingSet64/1MB,2); Status=$health.status; Collections=$health.result.collections.Count; Dashboard='http://127.0.0.1:6333/dashboard' } | Format-List
