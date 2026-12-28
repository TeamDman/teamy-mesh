#Requires -Version 7.4
# A small fixed CPU graph, no GPU access or host mounts.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run = [guid]::NewGuid().ToString('N')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
$folder=(New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "../.scratch/operator-fixture-$Run")).FullName
& (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe operators -Root $folder -Folder $folder
$data=Get-Content -LiteralPath (Join-Path $folder 'reference.bin') -Raw -Encoding utf8 |ConvertFrom-Json
if ($data.rows -ne 90 -or $data.samples -ne 1024 -or $data.blocks -ne 30 -or
    !$data.cpu -or !$data.digest -or $data.choices.Count -ne 2 -or $data.choices -contains 0 -or !$data.equal -or !$data.restored -or $data.version -ne '2.11.0+cu128') {
    throw 'Invalid operator fixture receipt'
}
$data
