#Requires -Version 7.4
# Recompute the checked-in CPU PEC decisions in the pinned offline image.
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
$folder=Join-Path (& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')) "pec-$Run"
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $folder=(New-Item -ItemType Directory -Path $folder).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe pec -Root $folder -Folder $folder
}
$data=Get-Content -LiteralPath (Join-Path $folder 'reference.bin') -Raw -Encoding utf8|ConvertFrom-Json
if ($data.torch -cne '2.11.0+cu128' -or $data.device -cne 'cpu' -or
    $data.charts -lt 2 -or $data.charts -gt 512 -or $data.chart_bounds.Count -eq 0 -or
    $data.charts -gt $data.chart_bounds[-1] -or ($data.sizes|Measure-Object -Sum).Sum -ne 512 -or
    $data.coarse_sha256 -cnotmatch '^[0-9a-f]{64}$' -or $data.labels_sha256 -cnotmatch '^[0-9a-f]{64}$') {
    throw 'Unexpected PEC fixture'
}
foreach ($key in 'sizes','rms','peak','reversed_faces','zero_area') {
    if ($data.$key.Count -ne $data.charts) {throw "Missing per-chart values for $key"}
}
if (($data.solved.chart -join ',') -cne '0,8') {throw 'Incorrect set of rejected projections'}
foreach ($solution in $data.solved) {
    if ($solution.uv.Count -notin (3..256) -or $solution.pins.Count -ne 2 -or
        $solution.pins[0] -eq $solution.pins[1]) {throw 'Unexpected UV solution'}
}
if (!$CaptureOnly) {
    $saved=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/pec.json') -Raw -Encoding utf8|ConvertFrom-Json
    if (($data|ConvertTo-Json -Depth 6 -Compress) -cne ($saved|ConvertTo-Json -Depth 6 -Compress)) {
        throw 'Pinned PEC controls changed'
    }
}
$data
