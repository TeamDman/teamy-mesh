#Requires -Version 7.4
# Recompute the checked-in CPU mesh operators in the pinned offline image.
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
$folder=Join-Path (& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')) "postprocess-$Run"
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $folder=(New-Item -ItemType Directory -Path $folder).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe postprocess -Root $folder -Folder $folder
}
$data=Get-Content -LiteralPath (Join-Path $folder 'reference.bin') -Raw -Encoding utf8|ConvertFrom-Json
if ($data.torch -cne '2.11.0+cu128' -or $data.device -cne 'cpu' -or $data.pairs -ne 20 -or
    $data.input_faces -ne 516 -or $data.retained_faces -ne 512 -or $data.retained_points -ne 289) {
    throw 'Invalid postprocess packet'
}
foreach ($key in 'input_sha256','faces_sha256','output_sha256') {
    if ($data.$key -cnotmatch '^[a-f0-9]{64}$') {throw "Invalid $key"}
}
if ($data.observations -ne 12 -or $data.dual.cells -ne 4096 -or $data.dual.points -le 0 -or $data.dual.split_points -le $data.dual.points -or
    $data.dual.faces -le 0 -or $data.dual.faces -gt 24576) { throw 'Invalid dual contour packet' }
foreach ($key in 'field_sha256','points_sha256','triangles_sha256','split_points_sha256','split_triangles_sha256','smooth_sha256') {
    if ($data.dual.$key -cnotmatch '^[a-f0-9]{64}$') { throw "Invalid dual contour $key" }
}
if (!$CaptureOnly) {
    $saved=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/postprocess.json') -Raw -Encoding utf8|ConvertFrom-Json
    if (($data|ConvertTo-Json -Compress) -cne ($saved|ConvertTo-Json -Compress)) {
        throw 'Pinned component or Taubin results changed'
    }
}
$data
