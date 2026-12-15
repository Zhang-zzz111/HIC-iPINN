param(
    [Parameter(Mandatory = $true)][string]$RunDirectory,
    [Parameter(Mandatory = $true)][ValidateSet('rise', 'fall')][string]$Direction,
    [Parameter(Mandatory = $true)][double]$FirstRunSeconds,
    [Parameter(Mandatory = $true)][string]$OutputCsv,
    [int]$TotalRepeats = 5
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$projectName = if ($Direction -eq 'rise') { 'rise.xml' } else { 'fall.xml' }
$project = Join-Path $RunDirectory $projectName
$geoCmd = if ($env:GEOSTUDIO_GEOCMD) { $env:GEOSTUDIO_GEOCMD } else { (Get-Command GeoCmd.exe).Source }

if (-not (Test-Path -LiteralPath $project)) {
    throw "Project not found: $project"
}

[xml]$xml = Get-Content -LiteralPath $project -Raw -Encoding UTF8
$analysisNames = @(
    $xml.GSIData.Analyses.Analysis |
        Where-Object { [string]$_.ToSolve -eq 'true' } |
        ForEach-Object { [string]$_.Name }
)
if ($analysisNames.Count -ne 40) {
    throw "Expected 40 target analyses, found $($analysisNames.Count)."
}

$records = @(
    [pscustomobject]@{
        direction = $Direction
        repeat = 1
        elapsed_seconds = $FirstRunSeconds
        exit_code = 0
        log_file = (Join-Path $RunDirectory 'batch.log')
    }
)
$records | Export-Csv -LiteralPath $OutputCsv -NoTypeInformation -Encoding UTF8

for ($repeat = 2; $repeat -le $TotalRepeats; $repeat++) {
    $log = Join-Path $RunDirectory ("batch_repeat_{0}.log" -f $repeat)
    if (Test-Path -LiteralPath $log) {
        Remove-Item -LiteralPath $log -Force
    }
    $arguments = @($project) + $analysisNames + @('/solve', "/log:$log")
    $stopwatch = [Diagnostics.Stopwatch]::StartNew()
    & $geoCmd @arguments
    $exitCode = $LASTEXITCODE
    $stopwatch.Stop()
    $elapsed = $stopwatch.Elapsed.TotalSeconds

    $records += [pscustomobject]@{
        direction = $Direction
        repeat = $repeat
        elapsed_seconds = $elapsed
        exit_code = $exitCode
        log_file = $log
    }
    $records | Export-Csv -LiteralPath $OutputCsv -NoTypeInformation -Encoding UTF8
    Write-Output ("REPEAT_DONE direction={0} repeat={1} seconds={2:F6} exit={3}" -f $Direction, $repeat, $elapsed, $exitCode)
    if ($exitCode -ne 0) {
        throw "GeoStudio $Direction repeat $repeat failed with exit code $exitCode."
    }
}

$values = @($records | ForEach-Object { [double]$_.elapsed_seconds })
$mean = ($values | Measure-Object -Average).Average
$sumSquares = 0.0
foreach ($value in $values) {
    $sumSquares += ($value - $mean) * ($value - $mean)
}
$std = [math]::Sqrt($sumSquares / ($values.Count - 1))
Write-Output ("FIVE_RUN_SUMMARY direction={0} mean={1:F6} std={2:F6} min={3:F6} max={4:F6}" -f $Direction, $mean, $std, ($values | Measure-Object -Minimum).Minimum, ($values | Measure-Object -Maximum).Maximum)
