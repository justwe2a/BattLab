# Native curl resume/retry; stop on slow/timeout failure and show manual links.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $projectRoot 'data/raw/matr'
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$files = @(
    @{ Name='MATR_batch_20170512.mat'; Bytes=3025320241; Url='https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download' },
    @{ Name='MATR_batch_20170630.mat'; Bytes=2007331155; Url='https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download' }
)
foreach ($file in $files) {
    $target = Join-Path $destination $file.Name
    if ((Test-Path -LiteralPath $target) -and (Get-Item -LiteralPath $target).Length -eq $file.Bytes) {
        Write-Output "Already downloaded: $target"
        continue
    }
    # Quick transient HTTP failures may retry; timeout/20s low-speed failures
    # exceed the 10s retry window and return immediately for manual recovery.
    & curl.exe -L --fail --continue-at - --retry 2 --retry-delay 1 --retry-max-time 10 --connect-timeout 15 --speed-limit 262144 --speed-time 20 --output $target $file.Url
    if ($LASTEXITCODE -ne 0) {
        foreach ($entry in $files) { Write-Output "$($entry.Url) -> $(Join-Path $destination $entry.Name)" }
        throw 'Download failed or too slow. Resume manually using the URLs above; partial file retained.'
    }
}
