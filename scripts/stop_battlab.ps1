param([switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pidFile = Join-Path $projectRoot 'artifacts/runtime/api.pid'
if (Test-Path $pidFile) {
    $backendPid = [int](Get-Content $pidFile)
    $backend = Get-CimInstance Win32_Process -Filter "ProcessId=$backendPid"
    if ($backend -and $backend.ExecutablePath -eq (Join-Path $projectRoot '.venv\Scripts\python.exe') -and $backend.CommandLine -match 'uvicorn apps.api.main:app') {
        # Windows venv Python can launch the base interpreter as its child.
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$backendPid" | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'uvicorn apps.api.main:app' } | ForEach-Object { Stop-Process -Id $_.ProcessId }
        Stop-Process -Id $backendPid -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $pidFile
}
if (-not $CpuOnly) { & (Join-Path $PSScriptRoot 'qdrant_service.ps1') stop }
Write-Output 'BattLab stopped. Saved experiments, reviews and model files are retained.'
