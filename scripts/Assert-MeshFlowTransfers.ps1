#Requires -Version 7.4
# Check a complete Turbo CUDA session. No model, device or helper process.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][object[]]$Measurements,
    [switch]$RequireReuse
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$expected=[ordered]@{
    Structure=[long]2584359952
    Shape512=[long]2584507456
    Shape1024=[long]2584507456
    Texture=[long]2584605760
}
$manifest=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw | ConvertFrom-Json
$full=[long]$manifest.turbo.size
$remaining=$full-317120
$previous=0L
$reads=0
$count=0
$uploaded=0L
$pidSeen=$null
foreach($device in $Measurements) {
    $item=$device.PSObject.Properties['flow_transfer']
    if (!$expected.Contains($device.stage)) {
        if ($item) {throw 'Received flow parameters on a non-sampler stage'}
        continue
    }
    if (!$item -or $count -ge 4 -or $device.stage -cne @($expected.Keys)[$count] -or
        $device.session_pid -lt 1 -or ($pidSeen -and $device.session_pid -ne $pidSeen)) {throw 'Missing or misordered supervised flow receipt'}
    $pidSeen=$device.session_pid
    $t=$item.Value
    $bytes=$expected[$device.stage]
    $remaining-=$bytes
    if ($t.uploaded_bytes -ne $bytes -or $t.uploaded_tensors -ne 640 -or
        $device.peak_allocated_bytes -lt $bytes -or $t.retained_host_bytes -notin 0,$remaining -or
        $t.file_read_bytes -notin 0,$full) {throw "Inconsistent Turbo transfer at $($device.stage)"}
    if ($t.file_read_bytes -eq 0) {
        if ($previous -ne ($remaining+$bytes)) {throw 'No verified source for the claimed reuse'}
    } else {
        $reads++
        if ($count -ne 0 -and $t.retained_host_bytes -ne 0) {throw 'A single-prefix reread must release the cache'}
    }
    $count++
    $previous=$t.retained_host_bytes
    $uploaded+=$bytes
}
if ($count -ne 4 -or $remaining -ne 0 -or !$reads -or ($RequireReuse -and $reads -ne 1)) {throw 'Incomplete Turbo upload or missing required cache hits'}
Write-Host ("Turbo   full reads {0}   bytes uploaded {1}   passes reusing verified host tensors {2}" -f $reads,$uploaded,(4-$reads))
