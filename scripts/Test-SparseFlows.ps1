#Requires -Version 7.4
# Run in a dedicated shell. Models and probes use one numerical CPU thread.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run,
    [Parameter(Mandatory)][string]$EncodingReceipt,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidateSet('shape512','shape1024','texture')][string[]]$Stages=@('shape512','shape1024','texture'),
    [string]$Root=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis'),
    [string]$Executable
)
$ErrorActionPreference='Stop'
if (!$Executable) { $Executable = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native }
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1')
$Executable=(Resolve-Path -LiteralPath $Executable).Path
$EncodingReceipt=(Resolve-Path -LiteralPath $EncodingReceipt).Path
$encoded=Get-Content -LiteralPath $EncodingReceipt -Raw | ConvertFrom-Json -Depth 32
$folder=(New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "../.scratch/sparse-flows-$Run")).FullName
$fixture=Join-Path $folder 'fixture'
$null=& (Join-Path $PSScriptRoot 'New-SparseFixture.ps1') -Folder $fixture
$oldProfile=$env:TEAMY_MESH_HOME
$oldRoot=$env:TEAMY_MESH_CACHE
function Confirm-MeshProbeBudget {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    $steam=Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue
    if($steam) { throw 'A Steam app is running. Deferring CPU comparisons.' }
    if((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'The CPU probe needs 14 GiB free host RAM'}
    if([IO.DriveInfo]::new([IO.Path]::GetPathRoot($folder)).AvailableFreeSpace -lt 1GB) {throw 'Less than 1 GiB scratch space'}
}

try {
    $env:TEAMY_MESH_HOME=Join-Path $folder 'profile'
    $env:TEAMY_MESH_CACHE=(Resolve-Path -LiteralPath $Root).Path
    foreach ($stage in $Stages) {
        Confirm-MeshProbeBudget
        $stageRoot=(New-Item -ItemType Directory -Path (Join-Path $folder $stage)).FullName
        $side=if($stage -eq 'shape512'){512}else{1024}
        $tokens=@($encoded.sequences | Where-Object { $_.preparation.resolution -eq $side })
        if($tokens.Count -ne 1 -or $tokens[0].preparation.source_sha256 -ne '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9') {
            throw "Expected one $side token grid for the caddy fixture"
        }
        if((Get-FileHash -LiteralPath $tokens[0].output).Hash -ne $tokens[0].sha256) { throw 'Token digest changed' }
        $argsList=@(
            '--output-format','json','model','sample','--variant','turbo','--seed','42','--precision','f32',
            '--stage',$stage,'--until','1','--conditioning',$tokens[0].output,
            '--occupancy',(Join-Path $fixture "mask-$($side/16).u8"),'--output',(Join-Path $stageRoot 'native')
        )
        if($stage -eq 'texture') { $argsList += @('--shape',(Join-Path $fixture 'shape.f32')) }
        Write-Host "Measuring the native $stage Euler step"
        & $Executable @argsList > (Join-Path $stageRoot 'native.json') 2> (Join-Path $stageRoot 'native.log')
        if($LASTEXITCODE) { Get-Content (Join-Path $stageRoot 'native.log') -Tail 8; throw "$stage native step failed" }
        Confirm-MeshProbeBudget
        Write-Host "Measuring the isolated $stage reference"
        & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -Probe flow -Stage $stage -Fixture $fixture -Root $Root -Folder $stageRoot -ReferenceMachine $ReferenceMachine -EncodingReceipt $EncodingReceipt
        $result=& (Join-Path $PSScriptRoot 'Compare-Flow.ps1') -Descriptor (Join-Path $stageRoot 'native/step-01.json') -Packet (Join-Path $stageRoot 'reference.bin')
        $result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $stageRoot 'comparison.json') -Encoding utf8NoBOM
        $result
    }
} finally {
    $env:TEAMY_MESH_HOME=$oldProfile
    $env:TEAMY_MESH_CACHE=$oldRoot
}
