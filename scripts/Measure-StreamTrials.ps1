#Requires -Version 7.4
# Read and verify existing synthetic runs. Never starts a model or GPU process.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ConditioningRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$CascadeRun,
    [Parameter(Mandatory)][ValidateCount(1,32)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string[]]$Runs,
    [ValidateCount(1,4)][ValidateSet('cached','residual','packed','batched')][string[]]$Layouts=@('cached','residual','packed'),
    [switch]$TemporaryOutput
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (@($Runs|Sort-Object -Unique).Count -ne $Runs.Count) {throw 'Run names must be distinct'}
function Get-MeshTrialMedian([double[]]$Readings){
    if (!$Readings.Count){throw 'No measurements'}
    $samples=@($Readings|Sort-Object)
    $middle=[int][math]::Floor($samples.Count/2)
    if ($samples.Count%2){return $samples[$middle]}
    ($samples[$middle-1]+$samples[$middle])/2
}
if (@($Layouts|Sort-Object -Unique).Count -ne $Layouts.Count) {throw 'Layouts must be distinct'}
$endpoints=$null
$baseline=0.0
foreach ($requested in $Layouts){
    $layout=$requested.ToLowerInvariant()
    $records=foreach($name in $Runs){
        $trial=& (Join-Path $PSScriptRoot 'Test-StreamTrial.ps1') -TraceRun $TraceRun -ConditioningRun $ConditioningRun -CascadeRun $CascadeRun -Run $name -Layout $layout -TemporaryOutput:$TemporaryOutput -CheckOnly
        if (!$trial.Comparable -or $trial.Layout -cne $layout -or $trial.Run -cne $name -or
            ($trial.Stages.Stage -join ',') -cne 'shape1024,texture' -or
            ($trial.Stages.VerifiedUpdates -join ',') -cne '4,12') {throw "Incomplete or resumed sample in $name ($layout)"}
        $pair=$trial.Stages.Terminal -join ','
        if ($endpoints -and $pair -cne $endpoints) {throw 'Mismatched terminal tensors'}
        $endpoints=$pair
        $trial
    }
    $records=@($records)
    $seconds=Get-MeshTrialMedian $records.TotalSeconds
    $ms=@($records|ForEach-Object {$_.Stages[0].SamplerMs+$_.Stages[1].SamplerMs})
    if ($seconds -le 0 -or @($ms|Where-Object {$_ -le 0}).Count) {throw 'Invalid timings'}
    if (!$baseline) {$baseline=$seconds}
    [pscustomobject]@{
        Layout=$layout; Trials=$records.Count; VerifiedUpdates=16*$records.Count
        Seconds=@($records.TotalSeconds); MedianSeconds=$seconds; MedianSamplerMs=Get-MeshTrialMedian $ms
        Baseline=$Layouts[0].ToLowerInvariant()
        ReductionPercent=100*($baseline-$seconds)/$baseline
        MaximumReservedMiB=($records.Stages.PeakReservedMiB|Measure-Object -Maximum).Maximum
        MinimumFreeMiB=($records.Stages.MinimumFreeMiB|Measure-Object -Minimum).Minimum
        BoardSamples=($records.Stages.Samples|Measure-Object -Sum).Sum
    }
}
