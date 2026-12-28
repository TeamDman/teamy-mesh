#Requires -Version 7.4
# Compare the original packet with the small synthetic table used in Rust tests.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$folder=Join-Path $PSScriptRoot "../.scratch/interpolation-$Run"
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $folder=(New-Item -ItemType Directory -Path $folder).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe interpolation -Root $folder -Folder $folder
}
$packet=Get-Item -LiteralPath (Join-Path $folder 'reference.bin')
if ($packet.LinkType -or $packet.Length -gt 16KB) {throw 'Unexpected interpolation reference'}
$expected=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/interpolation.json')|ConvertFrom-Json
$rows=Get-Content -Raw -LiteralPath $packet.FullName|ConvertFrom-Json
if ($rows.Count -ne 26 -or $expected.Count -ne 26) {throw 'Wrong number of interpolation queries'}
for ($i=0; $i -lt 26; $i++) {
    if ($rows[$i].Count -ne 8 -or $expected[$i].Count -ne 8) {throw 'Expected XYZ and five material values'}
    for ($c=0; $c -lt 8; $c++) {
        $value=$rows[$i][$c]
        if (($value -isnot [Double] -and $value -isnot [Int64]) -or ![double]::IsFinite($value) -or
            ([single]$value -ne [single]$expected[$i][$c])) {throw "Synthetic table differs at row $i column $c"}
    }
}
[pscustomobject]@{Queries=26;MaterialValues=130;PacketSHA256=(Get-FileHash -LiteralPath $packet.FullName).Hash}
