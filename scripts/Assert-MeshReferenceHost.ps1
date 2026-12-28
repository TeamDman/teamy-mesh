#Requires -Version 7.4
# Read the host state before admitting a synthetic GPU reference test.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
# The reference container limit is 23 GiB. Avoid overlapping independent
# CPU model loads or testing on a host below that budget.
if (Get-Process -Name teamy-mesh-native -ErrorAction SilentlyContinue) {throw 'Defer while a Mesh CPU model owner is present'}
if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 23MB) {throw 'Need 23 GiB free host RAM for this test'}
$machines=@(podman machine list --format=json | ConvertFrom-Json | Where-Object {$_.Name -ceq $ReferenceMachine -and $_.Running})
if ($LASTEXITCODE -or $machines.Count -ne 1) {throw 'Need the selected already running WSL machine'}
$rootless=& podman --connection $ReferenceMachine info --format '{{.Host.Security.Rootless}}'
if ($LASTEXITCODE -or $rootless -cne 'true') {throw 'Rootless connection required'}
$active=@(& podman --connection $ReferenceMachine ps --format '{{.ID}}')
if ($LASTEXITCODE -or $active.Count) {throw 'Defer this comparison while another container is running'}
