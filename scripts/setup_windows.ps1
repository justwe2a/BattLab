$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
$web = Join-Path $projectRoot 'apps/web'
$npm = Join-Path $projectRoot '.tools/npm.cmd'
if (-not (Test-Path -LiteralPath $npm)) {
    $npm = (Get-Command npm.cmd -ErrorAction Stop).Source
}
if (-not (Test-Path -LiteralPath $python)) {
    & py -3.13 -m venv (Join-Path $projectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.13 virtual environment.' }
}
& $python -m pip install -r (Join-Path $projectRoot 'requirements-cpu.txt')
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Python dependency check failed.' }
& $npm --prefix $web ci
if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
& $npm --prefix $web run build
if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
