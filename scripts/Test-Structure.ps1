#Requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [string]$Root = (Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis'),
    [string]$Exe,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$CaddyRun,
    [ValidateRange(0,1e20)][double]$MaxRmsError = 0.001,
    [ValidateRange(0,1e20)][double]$MaxAbsoluteError = 0.005
)
$ErrorActionPreference = 'Stop'
if (!$Exe) { $Exe = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native }
. (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1')
$exe = (Resolve-Path -LiteralPath $Exe).Path
$folder = (New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "../.scratch/decoder-$Run")).FullName
$native = Join-Path $folder 'native'
$previousHome = $env:TEAMY_MESH_HOME
$previousCache = $env:TEAMY_MESH_CACHE
try {
    $env:TEAMY_MESH_HOME = (New-Item -ItemType Directory -Path (Join-Path $folder 'profile')).FullName
    $env:TEAMY_MESH_CACHE = (Resolve-Path -LiteralPath $Root).Path
    $options=@{}
    $source=@('--fixture')
    if ($CaddyRun) {
        $options.CaddyRun=$CaddyRun
        $latent=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../.scratch/native-worker-$CaddyRun/probes/flow-Structure/step-12.f32")).Path
        $source=@('--latent',$latent)
        $case=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw | ConvertFrom-Json
    }
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -Probe structure -Root $Root -Folder $folder -ReferenceMachine $ReferenceMachine @options
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead((Join-Path $folder 'reference.bin')))
    try {
        $length = $reader.ReadUInt32()
        if ($length -lt 2 -or $length -gt 65536) { throw 'Invalid metadata length' }
        $header = [Text.Encoding]::UTF8.GetString($reader.ReadBytes($length)) | ConvertFrom-Json
        if ($header.device -ne 'cpu' -or $header.dtype -ne 'torch.float32') { throw 'Unexpected reference engine' }
        $header | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'reference.json')
        foreach ($name in 'logits-64.f32','occupancy-32.u8') {
            $size = if ($name -like 'logits*') { 1048576 } else { 32768 }
            $sha = if ($name -like 'logits*') { $header.logits } else { $header.occupancy }
            $data = $reader.ReadBytes($size)
            if ($data.Length -ne $size -or [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($data)) -ne $sha) { throw "Invalid $name" }
            $stream = [IO.File]::Open((Join-Path $folder $name),[IO.FileMode]::CreateNew)
            try { $stream.Write($data) } finally { $stream.Dispose() }
        }
        if ($reader.BaseStream.Position -ne $reader.BaseStream.Length) { throw 'Unexpected trailing bytes' }
    } finally { $reader.Dispose() }
    $receipt = Join-Path $folder 'native.json'
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & $exe --output-format json model structure @source --precision f32 --resolution 32 --compare $folder --output $native > $receipt
    if ($LASTEXITCODE) { throw "Native decoder failed with $LASTEXITCODE" }
    $actual = Get-Content -Raw -LiteralPath $receipt | ConvertFrom-Json -Depth 20
    if ($actual.weights.verified_sha256 -ne $header.weights -or $actual.latent_sha256 -ne $header.latent -or
        $actual.comparison.reference_sha256 -ne $header.logits -or $actual.comparison.count -ne 262144) { throw 'Model or input mismatch' }
    if ($CaddyRun -and ($actual.occupied -ne $case.grid32.count -or $actual.occupancy_sha256 -ne $case.grid32.sha256)) {
        throw 'Native standalone structure result disagrees with the retained worker grid'
    }
    if ($actual.differing_cells -ne 0 -or $actual.occupancy_sha256 -ne $header.occupancy -or
        $actual.comparison.max_absolute_error -gt $MaxAbsoluteError -or $actual.comparison.root_mean_square_error -gt $MaxRmsError) {
        throw "Structure mismatch, see $folder"
    }
    $actual | Select-Object occupied,cells,differing_cells
    $actual.comparison | Format-List
} finally {
    $env:TEAMY_MESH_HOME = $previousHome
    $env:TEAMY_MESH_CACHE = $previousCache
}
