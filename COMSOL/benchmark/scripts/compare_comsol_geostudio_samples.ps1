param(
    [string]$ComsolCsv = 'C:\Users\Administrator\Documents\多基线对比PINN\comsol_build\COMSOL_6代表工况节点总水头.csv',
    [string]$OutputCsv = 'C:\Users\Administrator\Documents\多基线对比PINN\comsol_build\COMSOL与GeoStudio_6代表工况节点交叉核查.csv',
    [switch]$Only08
)
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\Administrator\Documents\多基线对比PINN'
$geoBase = 'G:\Software\Pycharm\Project1\提交版程序\预测结果时间\GeoStudio批量结果_30m_40工况'
$nodes = Import-Csv -LiteralPath (Join-Path $root 'comsol_inputs\mesh_nodes_6601.csv') -Encoding UTF8
$comsol = Import-Csv -LiteralPath $ComsolCsv -Encoding UTF8

function Get-Key([double]$x, [double]$y) {
    $i = [int][math]::Round($x / 2.5)
    $bottom = 120.0 + 16.06566 * $i / 160.0
    $j = [int][math]::Round(40.0 * ($y - $bottom) / (220.0 - $bottom))
    return "$i|$j"
}

$nodeCoordinates = @{}
foreach ($node in $nodes) {
    $nodeCoordinates[[int]$node.node_id] = [pscustomobject]@{ x = [double]$node.x_m; y = [double]$node.y_m }
}

$cases = @(
    [pscustomobject]@{ direction='rise'; rate=0.8; folder='上升0.8' },
    [pscustomobject]@{ direction='rise'; rate=2.7; folder='上升2.7' },
    [pscustomobject]@{ direction='rise'; rate=4.7; folder='上升4.7' },
    [pscustomobject]@{ direction='fall'; rate=0.8; pattern='下降0\.8m' },
    [pscustomobject]@{ direction='fall'; rate=2.7; pattern='下降2\.7m' },
    [pscustomobject]@{ direction='fall'; rate=4.7; pattern='下降4\.7m' }
)
if ($Only08) { $cases = @($cases | Where-Object { $_.rate -eq 0.8 }) }

$summary = foreach ($case in $cases) {
    $day = [math]::Floor(30.0 / $case.rate + 1e-12)
    $directionFolder = if ($case.direction -eq 'rise') { '上升' } else { '下降' }
    $caseFolder = if ($case.direction -eq 'rise') {
        Join-Path (Join-Path $geoBase $directionFolder) $case.folder
    } else {
        (Get-ChildItem -LiteralPath (Join-Path $geoBase $directionFolder) -Directory |
            Where-Object { $_.Name -match $case.pattern } | Select-Object -First 1).FullName
    }
    if (-not $caseFolder) { throw "GeoStudio folder not found: $($case.direction) $($case.rate)" }
    $geoFile = Join-Path $caseFolder (('{0:D3}\node.csv' -f [int]$day))
    if (-not (Test-Path -LiteralPath $geoFile)) { throw "GeoStudio final-day file not found: $geoFile" }

    $comsolCase = @($comsol | Where-Object { $_.direction -eq $case.direction -and [math]::Abs([double]$_.rate - $case.rate) -lt 1e-9 })
    if ($comsolCase.Count -ne 6601) { throw "COMSOL point count mismatch: $($case.direction) $($case.rate) count=$($comsolCase.Count)" }
    $comsolByCoord = @{}
    foreach ($row in $comsolCase) {
        $comsolByCoord[(Get-Key ([double]$row.x_m) ([double]$row.y_m))] = [double]$row.total_head_m
    }

    $geoRows = Import-Csv -LiteralPath $geoFile
    if ($geoRows.Count -ne 6601) { throw "GeoStudio point count mismatch: $geoFile count=$($geoRows.Count)" }
    $sumAbs = 0.0; $sumSq = 0.0; $maxAbs = 0.0; $sumGeo = 0.0; $minGeo = [double]::PositiveInfinity; $maxGeo = [double]::NegativeInfinity
    $countGt01 = 0; $countGt05 = 0; $countGt1 = 0; $countGt5 = 0
    $maxX = 0.0; $maxY = 0.0; $maxGeoValue = 0.0; $maxComsolValue = 0.0
    foreach ($row in $geoRows) {
        $id = [int]$row.Node
        if (-not $nodeCoordinates.ContainsKey($id)) { throw "Missing coordinate for GeoStudio node $id" }
        $coord = $nodeCoordinates[$id]
        $key = Get-Key $coord.x $coord.y
        if (-not $comsolByCoord.ContainsKey($key)) { throw "Missing COMSOL coordinate $key" }
        $geoHead = [double]$row.TotalHead
        $diff = $comsolByCoord[$key] - $geoHead
        $abs = [math]::Abs($diff)
        $sumAbs += $abs
        $sumSq += $diff * $diff
        if ($abs -gt 0.1) { $countGt01++ }
        if ($abs -gt 0.5) { $countGt05++ }
        if ($abs -gt 1.0) { $countGt1++ }
        if ($abs -gt 5.0) { $countGt5++ }
        if ($abs -gt $maxAbs) {
            $maxAbs = $abs
            $maxX = $coord.x; $maxY = $coord.y
            $maxGeoValue = $geoHead; $maxComsolValue = $comsolByCoord[$key]
        }
        $sumGeo += $geoHead
        $minGeo = [math]::Min($minGeo, $geoHead)
        $maxGeo = [math]::Max($maxGeo, $geoHead)
    }
    $n = $geoRows.Count
    $rmse = [math]::Sqrt($sumSq / $n)
    [pscustomobject]@{
        direction = $case.direction
        rate_m_per_day = $case.rate
        final_day = [int]$day
        nodes = $n
        mae_m = [math]::Round($sumAbs / $n, 9)
        rmse_m = [math]::Round($rmse, 9)
        max_abs_m = [math]::Round($maxAbs, 9)
        max_abs_x_m = [math]::Round($maxX, 6)
        max_abs_y_m = [math]::Round($maxY, 6)
        geostudio_at_max_m = [math]::Round($maxGeoValue, 6)
        comsol_at_max_m = [math]::Round($maxComsolValue, 6)
        geostudio_head_range_m = [math]::Round($maxGeo - $minGeo, 6)
        nrmse_percent_of_range = if ($maxGeo -gt $minGeo) { [math]::Round(100.0 * $rmse / ($maxGeo - $minGeo), 6) } else { 0 }
        nodes_abs_gt_0p1m = $countGt01
        nodes_abs_gt_0p5m = $countGt05
        nodes_abs_gt_1m = $countGt1
        nodes_abs_gt_5m = $countGt5
        geostudio_file = $geoFile
    }
}

$summary | Export-Csv -LiteralPath $OutputCsv -NoTypeInformation -Encoding UTF8
$summary | Format-Table -AutoSize
