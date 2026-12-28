#Requires -Version 7.4
# Compare all native operator families with the already-local CPU reference.
# Run in a dedicated PowerShell process. No VM, service or GPU is started here.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run = [guid]::NewGuid().ToString('N'),
    [string]$Root=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis'),
    [string]$Executable
)
$ErrorActionPreference='Stop'
if (!$Executable) { $Executable = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native }
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1')
$Executable=(Resolve-Path -LiteralPath $Executable).Path
$Root=(Resolve-Path -LiteralPath $Root).Path
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$folder=Join-Path $scratch "numerics-$Run"
foreach ($prefix in 'numerics','decoder','conditioning','sparse-flows') {
    if (Test-Path -LiteralPath (Join-Path $scratch "$prefix-$Run")) {throw 'Use a fresh run name'}
}
$common=@{Root=$Root;ReferenceMachine=$ReferenceMachine}
$previousHome=$env:TEAMY_MESH_HOME
$previousCache=$env:TEAMY_MESH_CACHE

function Confirm-MeshNumericsBudget {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    if (Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue) {
        throw 'A Steam app is running. Deferring numerical probes.'
    }
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB free host RAM'}
    if ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($folder)).AvailableFreeSpace -lt 1GB) {throw 'Need 1 GiB scratch space'}
}

function Invoke-MeshNumericsStep([string]$Name,[string[]]$Arguments) {
    Confirm-MeshNumericsBudget
    Write-Host "Measuring native $Name"
    $receipt=Join-Path $folder "$Name.json"
    $log=Join-Path $folder "$Name.log"
    & $Executable --output-format json model @Arguments --precision f32 --output (Join-Path $folder $Name) > $receipt 2> $log
    if ($LASTEXITCODE) {Get-Content -LiteralPath $log -Tail 10; throw "Native $Name failed"}
}

try {
    Confirm-MeshNumericsBudget
    $null=New-Item -ItemType Directory -Path $folder
    $env:TEAMY_MESH_HOME=Join-Path $folder 'profile'
    $env:TEAMY_MESH_CACHE=$Root
    & (Join-Path $PSScriptRoot 'Test-Conditioning.ps1') @common -Exe $Executable -Run $Run
    $encoding=Join-Path $scratch "conditioning-$Run/native.json"
    $receipt=Get-Content -LiteralPath $encoding -Raw | ConvertFrom-Json -Depth 32
    $features=@($receipt.sequences | Where-Object { $_.preparation.resolution -eq 512 })
    if ($features.Count -ne 1) {throw 'Expected one caddy grid at 512'}
    Confirm-MeshNumericsBudget
    & (Join-Path $PSScriptRoot 'Test-Structure.ps1') @common -Exe $Executable -Run $Run
    $step=@('sample','--stage','structure','--conditioning',$features[0].output,'--variant','turbo','--seed','42','--until','1')
    Invoke-MeshNumericsStep 'structure' $step
    Confirm-MeshNumericsBudget
    $reference=(New-Item -ItemType Directory -Path (Join-Path $folder 'flow-reference')).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') @common -Probe flow -EncodingReceipt $encoding -Folder $reference
    $dense=& (Join-Path $PSScriptRoot 'Compare-Flow.ps1') -Descriptor (Join-Path $folder 'structure/step-01.json') -Packet (Join-Path $reference 'reference.bin')
    $dense | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'structure-comparison.json') -Encoding utf8NoBOM
    $dense
    & (Join-Path $PSScriptRoot 'Test-SparseFlows.ps1') @common -Run $Run -Executable $Executable -EncodingReceipt $encoding
    $fixture=Join-Path $scratch "sparse-flows-$Run/fixture"
    $shape=Join-Path $fixture 'shape.f32'
    $coarse=Join-Path $fixture 'mask-32.u8'
    $fine=Join-Path $fixture 'mask-64.u8'
    $texture=Join-Path $fixture 'texture.f32'
    $guide=Join-Path $folder 'surface/subdivisions.bin'
    Invoke-MeshNumericsStep 'cascade' @('decode','--target','cascade','--latent',$shape,'--occupancy',$coarse)
    Invoke-MeshNumericsStep 'surface' @('decode','--target','surface','--latent',$shape,'--occupancy',$fine)
    Invoke-MeshNumericsStep 'texture' @('decode','--target','texture','--latent',$texture,'--occupancy',$fine,'--guide',$guide)
    Confirm-MeshNumericsBudget
    $reference=(New-Item -ItemType Directory -Path (Join-Path $folder 'sparse-reference')).FullName
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') @common -Probe sparse -Folder $reference
    $decode=@{
        Fixture=$fixture
        Cascade=(Join-Path $folder 'cascade')
        Surface=(Join-Path $folder 'surface')
        Texture=(Join-Path $folder 'texture')
        Packet=(Join-Path $reference 'reference.bin')
    }
    $sparse=& (Join-Path $PSScriptRoot 'Compare-Sparse.ps1') @decode
    $sparse | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'sparse-comparison.json') -Encoding utf8NoBOM
    $sparse
    Write-Host "Passed numerical comparisons for run $Run in $scratch"
} finally {
    $env:TEAMY_MESH_HOME=$previousHome
    $env:TEAMY_MESH_CACHE=$previousCache
}
