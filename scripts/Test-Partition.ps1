#Requires -Version 7.4
# Recompute the checked-in CPU partition decisions in the pinned offline image.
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
$folder=Join-Path (& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')) "partition-$Run"
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $folder=(New-Item -ItemType Directory -Path $folder).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe partition -Root $folder -Folder $folder
}
$data=Get-Content -LiteralPath (Join-Path $folder 'reference.bin') -Raw -Encoding utf8|ConvertFrom-Json
if ($data.torch -cne '2.11.0+cu128' -or $data.device -cne 'cpu' -or
    $data.observations -ne 10 -or $data.sites.Count -ne 108 -or $data.cells -notin (100..2000) -or
    $data.solid -lt $data.shell -or $data.solid -gt $data.cells -or $data.free -lt 1 -or
    $data.boundary -lt 4 -or $data.cells_sha256 -cnotmatch '^[0-9a-f]{64}$' -or
    $data.classified_sha256 -cnotmatch '^[0-9a-f]{64}$') {throw 'Invalid synthetic partition'}
foreach ($point in $data.sites) {
    if ($point.Count -ne 3) {throw 'Expected 3D sites'}
    foreach ($word in $point) {
        if ($word -lt 0 -or $word -gt [uint32]::MaxValue) {throw 'Invalid site component'}
    }
}
if (!$CaptureOnly) {
    $saved=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/partition.json') -Raw -Encoding utf8|ConvertFrom-Json
    if (($data|ConvertTo-Json -Depth 6 -Compress) -cne ($saved|ConvertTo-Json -Depth 6 -Compress)) {
        throw 'Pinned partition controls changed'
    }
}
$data
