$ErrorActionPreference = 'Stop'
$portionnetRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$portionnetLogs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Path $portionnetLogs -Force | Out-Null
Push-Location -LiteralPath $portionnetRoot
try {
    foreach ($portionnetSeed in @(13, 2023)) {
        $portionnetRun = "models/portionnet/runs/metafood3d-v2-repro-seed$portionnetSeed-v1"
        $portionnetLog = Join-Path $portionnetLogs "replication-seed$portionnetSeed.log"
        if (Test-Path -LiteralPath (Join-Path $portionnetRun 'summary.json')) {
            Write-Output "Found completed seed $portionnetSeed at $portionnetRun."
            continue
        }
        $portionnetArgs = @('-u', '-X', 'utf8', '-m', 'ml.portionnet.metafood3d_v2_train', '--seed', "$portionnetSeed", '--output', $portionnetRun)
        if (Test-Path -LiteralPath (Join-Path $portionnetRun 'last.pt')) {
            $portionnetArgs += '--resume'
        }
        $portionnetStarted = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(8)).ToString('o')
        "[$portionnetStarted] python $($portionnetArgs -join ' ')" | Tee-Object -FilePath $portionnetLog -Append
        & '.\.venv-portionnet\Scripts\python.exe' @portionnetArgs *>&1 | Tee-Object -FilePath $portionnetLog -Append
        if ($LASTEXITCODE -ne 0) { throw "Training seed $portionnetSeed exited with code $LASTEXITCODE." }
        $portionnetFinished = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(8)).ToString('o')
        "[$portionnetFinished] Seed $portionnetSeed finished." | Tee-Object -FilePath $portionnetLog -Append
    }
} finally {
    Pop-Location
}
