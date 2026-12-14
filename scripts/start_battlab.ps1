param([switch]$OpenBrowser, [switch]$SkipWarmup, [switch]$CpuOnly, [ValidateRange(1,65535)][int]$Port=8000)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $projectRoot 'artifacts/runtime'
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$pidFile = Join-Path $runtime 'api.pid'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run scripts/setup_windows.ps1 first.' }
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
if (-not $CpuOnly) { & (Join-Path $PSScriptRoot 'qdrant_service.ps1') start }
if (-not (Test-Path (Join-Path $projectRoot 'apps/web/dist/index.html'))) {
    $npm = Join-Path $projectRoot '.tools/npm.cmd'
    if (-not (Test-Path -LiteralPath $npm)) { $npm = (Get-Command npm.cmd -ErrorAction Stop).Source }
    & $npm --prefix (Join-Path $projectRoot 'apps/web') run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed. See npm output.' }
}
$url = "http://127.0.0.1:$Port"
$healthy = $false
if (Test-Path -LiteralPath $pidFile) {
    $backendPid = [int](Get-Content -LiteralPath $pidFile)
    $backend = Get-CimInstance Win32_Process -Filter "ProcessId=$backendPid"
    if ($backend -and $backend.ExecutablePath -eq $python -and $backend.CommandLine -match 'uvicorn apps.api.main:app') {
        if ($backend.CommandLine -notmatch "--port\s+$Port(?:\s|$)") { throw 'This checkout already has a backend on a different port. Stop it first.' }
        try { $null = Invoke-RestMethod "$url/api/system/status" -TimeoutSec 2; $healthy = $true } catch { throw "The existing backend is unresponsive. See $runtime/api.stderr.log" }
    }
}
if (-not $healthy) {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port is occupied. Pick another port with -Port." }
    $backend = Start-Process -FilePath $python -ArgumentList @('-m','uvicorn','apps.api.main:app','--host','127.0.0.1','--port',"$Port") -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtime 'api.stdout.log') -RedirectStandardError (Join-Path $runtime 'api.stderr.log') -PassThru
    $backend.Id | Set-Content -LiteralPath $pidFile
    for ($attempt=0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 500
        try { $null = Invoke-RestMethod "$url/api/system/status" -TimeoutSec 2; $healthy = $true; break } catch {}
        if ($backend.HasExited) { break }
    }
    if (-not $healthy) { throw "Backend did not start. See $runtime/api.stderr.log" }
}
if (-not ($CpuOnly -or $SkipWarmup)) { Invoke-RestMethod "$url/api/system/warmup" -Method Post -TimeoutSec 5 | Out-Null }
Write-Output "BattLab ready at $url"
if ($OpenBrowser) { Start-Process $url }
