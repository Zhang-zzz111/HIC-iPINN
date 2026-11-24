param(
    [Parameter(Mandatory = $true)][string]$RiseInput,
    [Parameter(Mandatory = $true)][string]$FallInput,
    [Parameter(Mandatory = $true)][string]$RiseOutput,
    [Parameter(Mandatory = $true)][string]$FallOutput
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Invariant = [System.Globalization.CultureInfo]::InvariantCulture

function Read-GeoStudioXml([string]$Path) {
    $doc = New-Object System.Xml.XmlDocument
    $doc.PreserveWhitespace = $true
    $doc.Load($Path)
    return $doc
}

function Format-Number([double]$Value) {
    return $Value.ToString('0.############', $Invariant)
}

function Get-Rate([string]$Name, [ValidateSet('rise', 'fall')][string]$Direction) {
    $pattern = if ($Direction -eq 'rise') {
        '^上升([0-9]+(?:\.[0-9]+)?)$'
    }
    else {
        '下降([0-9]+(?:\.[0-9]+)?)m'
    }
    $match = [regex]::Match($Name, $pattern)
    if (-not $match.Success) {
        return $null
    }
    return [double]::Parse($match.Groups[1].Value, $Invariant)
}

function Get-NamedRate([string]$Name, [ValidateSet('rise', 'fall')][string]$Direction) {
    $pattern = if ($Direction -eq 'rise') {
        '^库水位上升([0-9]+(?:\.[0-9]+)?)m/d'
    }
    else {
        '^库水位下降([0-9]+(?:\.[0-9]+)?)m/d'
    }
    $match = [regex]::Match($Name, $pattern)
    if (-not $match.Success) {
        return $null
    }
    return [double]::Parse($match.Groups[1].Value, $Invariant)
}

function Test-TargetRate([double]$Rate) {
    $tenths = [int][math]::Round($Rate * 10.0)
    return ($tenths -ge 8 -and $tenths -le 47 -and [math]::Abs($Rate - $tenths / 10.0) -lt 1e-9)
}

function Get-DayCap([double]$Rate) {
    $tenths = [int][math]::Round($Rate * 10.0)
    return [int][math]::Floor(300.0 / $tenths)
}

function Set-ToSolveNode([System.Xml.XmlElement]$Analysis, [bool]$Value) {
    $node = $Analysis.SelectSingleNode('ToSolve')
    if ($null -eq $node) {
        $node = $Analysis.OwnerDocument.CreateElement('ToSolve')
        $method = $Analysis.SelectSingleNode('Method')
        if ($null -ne $method) {
            [void]$Analysis.InsertAfter($node, $method)
        }
        else {
            [void]$Analysis.AppendChild($node)
        }
    }
    $node.InnerText = if ($Value) { 'true' } else { 'false' }
}

function Set-TimeIncrements([System.Xml.XmlElement]$Analysis, [int]$DayCap) {
    $timeIncrements = $Analysis.SelectSingleNode('TimeIncrements')
    if ($null -eq $timeIncrements) {
        throw "Analysis $($Analysis.ID) has no TimeIncrements node."
    }
    $timeIncrements.SelectSingleNode('Duration').InnerText = [string]$DayCap
    $timeIncrements.SelectSingleNode('IncrementCount').InnerText = [string]$DayCap
    $timeSteps = $timeIncrements.SelectSingleNode('TimeSteps')
    if ($null -eq $timeSteps) {
        throw "Analysis $($Analysis.ID) has no TimeSteps node."
    }
    $timeSteps.RemoveAll()
    $timeSteps.SetAttribute('Len', [string]$DayCap)
    for ($day = 1; $day -le $DayCap; $day++) {
        $step = $Analysis.OwnerDocument.CreateElement('TimeStep')
        $step.SetAttribute('Step', '1')
        $step.SetAttribute('ElapsedTime', [string]$day)
        $step.SetAttribute('Save', 'true')
        [void]$timeSteps.AppendChild($step)
    }
}

function Set-BoundaryPoints(
    [System.Xml.XmlElement]$Function,
    [double]$StartHead,
    [double]$EndHead,
    [int]$DayCap
) {
    $points = $Function.SelectSingleNode('Points')
    if ($null -eq $points) {
        $points = $Function.OwnerDocument.CreateElement('Points')
        [void]$Function.AppendChild($points)
    }
    $points.RemoveAll()
    $points.SetAttribute('Len', '2')

    $p0 = $Function.OwnerDocument.CreateElement('Point')
    $p0.SetAttribute('X', '0')
    $p0.SetAttribute('Y', (Format-Number $StartHead))
    [void]$points.AppendChild($p0)

    $p1 = $Function.OwnerDocument.CreateElement('Point')
    $p1.SetAttribute('X', [string]$DayCap)
    $p1.SetAttribute('Y', (Format-Number $EndHead))
    [void]$points.AppendChild($p1)
}

function Repair-Project(
    [string]$InputPath,
    [string]$OutputPath,
    [ValidateSet('rise', 'fall')][string]$Direction
) {
    $doc = Read-GeoStudioXml $InputPath
    $analyses = @($doc.SelectNodes('/GSIData/Analyses/Analysis'))
    $contexts = @($doc.SelectNodes('/GSIData/Contexts/Context'))
    $boundaryConditions = @($doc.SelectNodes('/GSIData/BCs/BC'))
    $boundaryFunctions = @($doc.SelectNodes('/GSIData/Functions/Boundary/Hydraulic/BoundFns/BoundFn'))

    $contextByAnalysis = @{}
    foreach ($context in $contexts) {
        $contextByAnalysis[[int]$context.AnalysisID] = $context
    }

    $bcByRate = @{}
    foreach ($bc in $boundaryConditions) {
        $rate = Get-NamedRate ([string]$bc.Name) $Direction
        if ($null -ne $rate -and (Test-TargetRate $rate)) {
            $bcByRate[[int][math]::Round($rate * 10.0)] = $bc
        }
    }

    $functionByRate = @{}
    foreach ($function in $boundaryFunctions) {
        $rate = Get-NamedRate ([string]$function.Name) $Direction
        if ($null -ne $rate -and (Test-TargetRate $rate)) {
            $functionByRate[[int][math]::Round($rate * 10.0)] = $function
        }
    }

    $repaired = 0
    foreach ($analysis in $analyses) {
        $rate = Get-Rate ([string]$analysis.Name) $Direction
        $isTarget = ($null -ne $rate -and (Test-TargetRate $rate))
        Set-ToSolveNode $analysis $isTarget
        if (-not $isTarget) {
            continue
        }

        $rateTenths = [int][math]::Round($rate * 10.0)
        $dayCap = Get-DayCap $rate
        Set-TimeIncrements $analysis $dayCap

        if (-not $contextByAnalysis.ContainsKey([int]$analysis.ID)) {
            throw "No context for analysis $($analysis.ID): $($analysis.Name)"
        }
        if (-not $bcByRate.ContainsKey($rateTenths)) {
            throw "No boundary condition for rate $rate m/d"
        }
        if (-not $functionByRate.ContainsKey($rateTenths)) {
            throw "No boundary function for rate $rate m/d"
        }

        $context = $contextByAnalysis[[int]$analysis.ID]
        $line2 = $context.SelectSingleNode("GeometryUsesHydraulicBCs/GeometryUsesHydraulicBC[@ID='Lines-2']")
        if ($null -eq $line2) {
            throw "No Lines-2 boundary use for analysis $($analysis.ID): $($analysis.Name)"
        }
        $bc = $bcByRate[$rateTenths]
        $function = $functionByRate[$rateTenths]
        $line2.SetAttribute('Entry', [string]$bc.ID)

        $hydraulic = [string]$bc.Hydraulic
        if ($hydraulic -notmatch 'HydBoundFnNum=[0-9]+') {
            throw "BC $($bc.ID) has no HydBoundFnNum: $hydraulic"
        }
        $bc.SetAttribute('Hydraulic', [regex]::Replace($hydraulic, 'HydBoundFnNum=[0-9]+', "HydBoundFnNum=$($function.ID)"))

        $startHead = if ($Direction -eq 'rise') { 145.0 } else { 175.0 }
        $endHead = if ($Direction -eq 'rise') {
            $startHead + $rate * $dayCap
        }
        else {
            $startHead - $rate * $dayCap
        }
        Set-BoundaryPoints $function $startHead $endHead $dayCap
        $repaired++
    }

    if ($repaired -ne 40) {
        throw "Expected 40 target analyses in $InputPath, repaired $repaired."
    }

    $fileInfo = $doc.SelectSingleNode('/GSIData/FileInfo')
    if ($null -ne $fileInfo) {
        $suffix = if ($Direction -eq 'rise') { '上升_30m_40工况_已修正' } else { '下降_30m_40工况_已修正' }
        $fileInfo.SetAttribute('Title', $suffix)
    }

    $parent = Split-Path -Parent $OutputPath
    if (-not (Test-Path -LiteralPath $parent)) {
        [void](New-Item -ItemType Directory -Path $parent -Force)
    }
    $doc.Save($OutputPath)
    Write-Output "$Direction repaired=$repaired output=$OutputPath"
}

Repair-Project $RiseInput $RiseOutput 'rise'
Repair-Project $FallInput $FallOutput 'fall'
