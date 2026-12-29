#Requires -Version 7.4
# Recompute the checked-in CPU midpoint decisions in the pinned offline image.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run = [guid]::NewGuid().ToString('N'),
    [switch]$CaptureOnly,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
$folder=Join-Path (& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')) "midpoint-$Run"
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $folder=(New-Item -ItemType Directory -Path $folder).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe midpoint -Root $folder -Folder $folder
}
$data=Get-Content -LiteralPath (Join-Path $folder 'reference.bin') -Raw -Encoding utf8|ConvertFrom-Json
if ($data.torch -cne '2.11.0+cu128' -or $data.device -cne 'cpu' -or
    $data.rounds.Count -notin (1..128) -or $data.faces -notin (1..192) -or $data.points -notin (4..256)) {
    throw 'Invalid midpoint result'
}
foreach ($name in 'input_points_sha256','input_faces_sha256','output_points_sha256','output_faces_sha256') {
    if ($data.$name -cnotmatch '^[a-f0-9]{64}$') {throw "Invalid $name"}
}
foreach ($round in $data.rounds) {
    if ($round.candidates -lt 0 -or $round.candidates -gt 768 -or
        $round.selected -lt 0 -or $round.selected -gt $round.candidates -or $round.pairs_sha256 -cnotmatch '^[a-f0-9]{64}$') {
        throw 'Invalid midpoint decisions'
    }
}
if (!$CaptureOnly) {
    $saved=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/midpoint.json') -Raw -Encoding utf8|ConvertFrom-Json
    if (($data|ConvertTo-Json -Depth 6 -Compress) -cne ($saved|ConvertTo-Json -Depth 6 -Compress)) {
        throw 'Pinned midpoint controls changed'
    }
}
$data
