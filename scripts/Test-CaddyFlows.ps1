#Requires -Version 7.4
# Replay retained synthetic inputs with the pinned Comfy model. No evaluation
# of arbitrary files, source images, model downloads or GPU activity.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidateSet('shape512','shape1024','texture')][string[]]$Stages=@('shape512','shape1024','texture'),
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [string]$Root=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$data=(Resolve-Path -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun/probes")).Path
$folder=Join-Path $scratch "caddy-flows-$Run"
if (Test-Path -LiteralPath $folder) {throw 'Use a fresh run name'}
$manifest=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw | ConvertFrom-Json
foreach($stage in $Stages){
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    if(Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue) {
        throw 'A Steam app is running. Deferring CPU reference.'
    }
    if((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB free host RAM'}
    $key=switch ($stage) { 'shape512' {'Shape512'} 'shape1024' {'Shape1024'} 'texture' {'Texture'} }
    $descriptor=Join-Path $data "flow-$key/step-01.json"
    $native=Get-Content -LiteralPath $descriptor -Raw | ConvertFrom-Json
    $grid=if ($stage -eq 'shape512') {$manifest.grid32} else {$manifest.grid64}
    if (!$grid -or $native.stage -ne $stage -or $native.occupancy_sha256 -ne $grid.sha256 -or $native.tokens -ne $grid.count) {
        throw 'Unrecognized synthetic caddy grid'
    }
    $out=(New-Item -ItemType Directory -Path (Join-Path $folder $stage)).FullName
    $clock=[Diagnostics.Stopwatch]::StartNew()
    Write-Host "Measuring the isolated $stage first step with $($native.tokens) active caddy cells"
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -Probe flow -Stage $stage -CaddyRun $WorkerRun -Root $Root -Folder $out -ReferenceMachine $ReferenceMachine
    $seconds=$clock.Elapsed.TotalSeconds
    $result=& (Join-Path $PSScriptRoot 'Compare-Flow.ps1') -Caddy -Descriptor $descriptor -Packet (Join-Path $out 'reference.bin')
    $result | Add-Member -NotePropertyName ReferenceWallSeconds -NotePropertyValue $seconds
    $result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out 'comparison.json') -Encoding utf8NoBOM
    $result
}
