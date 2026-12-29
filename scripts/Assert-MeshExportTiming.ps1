#Requires -Version 7.4
# Inspect the native export's non-overlapping intervals without running a model.
[CmdletBinding()]
param(
    [Parameter(Mandatory)]$Timing,
    [Parameter(Mandatory,ParameterSetName='Assembly')][uint64]$ElapsedMs,
    [Parameter(Mandatory,ParameterSetName='Worker')][double]$StageSeconds
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$phases=@($Timing.phases)
if ($phases.Count -lt 4 -or $phases[0].name -cne 'Validating source' -or
    $phases[-1].name -cne 'Writing GLB' -or $phases.name -cnotcontains 'Encoding GLB' -or
    $phases.name -cnotcontains 'Inspecting GLB') {throw 'Missing native export phase'}
$total=0L
$last=''
foreach($part in $phases){
    if (!$part.name -or $part.name -ceq $last -or $part.elapsed_us -lt 0) {throw 'Invalid native export interval'}
    $last=$part.name
    $total+=[long]$part.elapsed_us
}
if ($total -ne $Timing.elapsed_us -or $total -le 0) {throw 'Export phase duration mismatch'}
if ($PSCmdlet.ParameterSetName -ceq 'Assembly') {
    if ([math]::Floor($total / 1000) -ne $ElapsedMs) {throw 'Native assembly time does not match its receipt'}
} elseif (![double]::IsFinite($StageSeconds) -or $StageSeconds*1000000 -lt $total) {
    throw 'Export phases exceeded the outer worker duration'
}
$peak=$phases|Sort-Object elapsed_us -Descending|Select-Object -First 1
Write-Host ("GLB export   {0} intervals   {1:n3} s   longest   {2}   {3:n3} s" -f $phases.Count,($total/1000000),$peak.name,($peak.elapsed_us/1000000))
