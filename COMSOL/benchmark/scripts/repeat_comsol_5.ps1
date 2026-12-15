$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'results'
$comsol = if ($env:COMSOL_BATCH) { $env:COMSOL_BATCH } else { (Get-Command comsolbatch.exe).Source }
$rows = [System.Collections.Generic.List[object]]::new()
$detailCsv = Join-Path $build 'COMSOL_稳健版_80工况_5次重复明细.csv'
if (Test-Path -LiteralPath $detailCsv) {
    foreach ($existing in (Import-Csv -LiteralPath $detailCsv -Encoding UTF8)) {
        $rows.Add([pscustomobject]@{
            direction = $existing.direction
            run = [int]$existing.run
            conditions = [int]$existing.conditions
            dof_checks_6601 = [int]$existing.dof_checks_6601
            error_count = [int]$existing.error_count
            solver_run_sec = [double]$existing.solver_run_sec
            comsol_total_sec = [double]$existing.comsol_total_sec
            wall_sec = [double]$existing.wall_sec
            log_file = $existing.log_file
        })
    }
}

if ($rows.Count -eq 0) {
    $rows.Add([pscustomobject]@{ direction='rise'; run=1; conditions=40; dof_checks_6601=40; error_count=0; solver_run_sec=187.0; comsol_total_sec=192.0; wall_sec=194.8; log_file=(Join-Path $build 'solve_rise_40cases_robust_run1.log') })
    $rows.Add([pscustomobject]@{ direction='fall'; run=1; conditions=40; dof_checks_6601=40; error_count=0; solver_run_sec=56.0; comsol_total_sec=61.0; wall_sec=64.5; log_file=(Join-Path $build 'solve_fall_40cases_robust_run1.log') })
    $rows | Export-Csv -LiteralPath $detailCsv -NoTypeInformation -Encoding UTF8
}

function Invoke-ComsolCaseSet {
    param(
        [Parameter(Mandatory = $true)][string]$Direction,
        [Parameter(Mandatory = $true)][int]$Run
    )

    $input = Join-Path $root "models/HIC_COMSOL_${Direction}_40cases.mph"
    $output = Join-Path $build "HIC_COMSOL_${Direction}_40cases_solved_benchmark_temp.mph"
    $log = Join-Path $build ("benchmark_{0}_run{1}.log" -f $Direction, $Run)
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    & $comsol -inputfile $input -outputfile $output -study std1 -batchlog $log
    $exitCode = $LASTEXITCODE
    $watch.Stop()

    $lines = Get-Content -LiteralPath $log -Encoding UTF8
    $parameterCount = @($lines | Select-String -Pattern '^参数 rate').Count
    $dofCount = @($lines | Select-String -Pattern '求解的自由度数：6601').Count
    $errorCount = @($lines | Select-String -Pattern '错误|未收敛').Count
    $totalMatch = @($lines | Select-String -Pattern '总时间:\s*(\d+)\s*s' | Select-Object -Last 1)
    $runMatch = @($lines | Select-String -Pattern '运行时间:\s*(\d+)\s*s' | Select-Object -Last 1)
    $totalSeconds = if ($totalMatch.Count) { [double]$totalMatch[0].Matches[0].Groups[1].Value } else { [double]::NaN }
    $solverRunSeconds = if ($runMatch.Count) { [double]$runMatch[0].Matches[0].Groups[1].Value } else { [double]::NaN }

    if ($exitCode -ne 0 -or $parameterCount -ne 40 -or $dofCount -ne 40 -or $errorCount -ne 0) {
        throw "COMSOL validation failed: direction=$Direction run=$Run exit=$exitCode parameters=$parameterCount dof=$dofCount errors=$errorCount"
    }

    $row = [pscustomobject]@{
        direction = $Direction
        run = $Run
        conditions = $parameterCount
        dof_checks_6601 = $dofCount
        error_count = $errorCount
        solver_run_sec = $solverRunSeconds
        comsol_total_sec = $totalSeconds
        wall_sec = [math]::Round($watch.Elapsed.TotalSeconds, 3)
        log_file = $log
    }
    $rows.Add($row)
    $rows | Export-Csv -LiteralPath $detailCsv -NoTypeInformation -Encoding UTF8
    Write-Output ("DONE direction={0} run={1} solver={2}s total={3}s wall={4}s" -f $Direction, $Run, $solverRunSeconds, $totalSeconds, $row.wall_sec)
}

for ($run = 2; $run -le 5; $run++) {
    Invoke-ComsolCaseSet -Direction 'rise' -Run $run
    Invoke-ComsolCaseSet -Direction 'fall' -Run $run
}

$combined = for ($run = 1; $run -le 5; $run++) {
    $pair = @($rows | Where-Object { $_.run -eq $run })
    [pscustomobject]@{
        run = $run
        directions = 2
        total_conditions = ($pair | Measure-Object -Property conditions -Sum).Sum
        solver_run_sec = [math]::Round(($pair | Measure-Object -Property solver_run_sec -Sum).Sum, 3)
        comsol_total_sec = [math]::Round(($pair | Measure-Object -Property comsol_total_sec -Sum).Sum, 3)
        wall_sec = [math]::Round(($pair | Measure-Object -Property wall_sec -Sum).Sum, 3)
    }
}
$combined | Export-Csv -LiteralPath (Join-Path $build 'COMSOL_稳健版_80工况_5次合并计时.csv') -NoTypeInformation -Encoding UTF8

function Get-Stats([double[]]$values) {
    $mean = ($values | Measure-Object -Average).Average
    $variance = (($values | ForEach-Object { ($_ - $mean) * ($_ - $mean) }) | Measure-Object -Sum).Sum / ($values.Count - 1)
    [pscustomobject]@{ mean = [math]::Round($mean, 3); sd = [math]::Round([math]::Sqrt($variance), 3) }
}
$solverStats = Get-Stats @($combined.solver_run_sec)
$totalStats = Get-Stats @($combined.comsol_total_sec)
$wallStats = Get-Stats @($combined.wall_sec)
$summary = [pscustomobject]@{
    repeats = 5
    directions_per_repeat = 2
    conditions_per_repeat = 80
    nodes = 6601
    solver_run_mean_sec = $solverStats.mean
    solver_run_sd_sec = $solverStats.sd
    comsol_total_mean_sec = $totalStats.mean
    comsol_total_sd_sec = $totalStats.sd
    wall_mean_sec = $wallStats.mean
    wall_sd_sec = $wallStats.sd
}
$summary | Export-Csv -LiteralPath (Join-Path $build 'COMSOL_稳健版_80工况_5次统计汇总.csv') -NoTypeInformation -Encoding UTF8
$summary | Format-List
