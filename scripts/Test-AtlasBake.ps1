#Requires -Version 7.4
# Project the synthetic worker's own materials into a fixed reference layout.
# No models, GPU contexts or Python are needed. All comparisons are local.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$DecoderRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput,
    [switch]$CheckOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
function Assert-MeshBakeConditions {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
}
function Invoke-MeshAtlasTest([string[]]$Options) {
    $data=& $mesh --output-format json @Options
    if ($LASTEXITCODE){throw "Mesh failed during $($Options[0])"}
    return $data|ConvertFrom-Json -Depth 64
}
Assert-MeshBakeConditions
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$scratch=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')
$testRoot=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$cache=Join-Path $testRoot "native-worker-$WorkerRun"
$hashes=& (Join-Path $PSScriptRoot 'Test-NativeReplay.ps1') -WorkerRun $WorkerRun -TemporaryOutput:$TemporaryOutput
if ($hashes.Backend -cnotin 'native-cuda-bf16-vae','native-cuda-session') {throw 'Choose a verified caddy with the BF16 VAE'}
$probes=Join-Path $cache 'probes'
$reference=Join-Path $scratch "caddy-trace-$DecoderRun/capture"
$null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -Decoders -CheckOnly -Run $DecoderRun
$target=Join-Path $reference 'model.glb'
$original=Invoke-MeshAtlasTest @('inspect','--glb',$target)
$digest=(Get-FileHash -LiteralPath $target).Hash
$pair=@('--surface',"$probes/decode-Surface",'--appearance',"$probes/decode-Texture")
$grid=Join-Path $probes 'decode-Cascade/occupancy-64.u8'
$observed=Invoke-MeshAtlasTest (@('model','compare','--capture',$reference)+$pair)
if (!$observed.passed -or !$observed.identical_indices -or $observed.positions.peak -or $observed.materials.peak) {
    throw 'Compare identical decoded geometry and materials'
}
$root=Join-Path $testRoot "atlas-bake-$Run"
if (!$CheckOnly) {
    if (Test-Path -LiteralPath $root) {throw 'Choose a fresh output label'}
    $null=New-Item -ItemType Directory -Path $root
}
$folder=Get-Item -LiteralPath $root
if ($folder.LinkType -or !$folder.PSIsContainer) {throw 'Unexpected bake folder'}
foreach ($mode in 'volume','vertex') {
    Assert-MeshBakeConditions
    $asset=Join-Path $root "$mode.glb"
    $receipt=Join-Path $root "$mode.json"
    if (!$CheckOnly) {
        $options=@('model','bake','--onto',$target,'--output',$asset)+$pair
        if ($mode -eq 'volume') {$options+=@('--occupancy',$grid)}
        $proof=Invoke-MeshAtlasTest $options
        $proof|ConvertTo-Json -Depth 64|Set-Content -LiteralPath $receipt -Encoding utf8NoBOM
        $preview=Join-Path $root "$mode.png"
        $null=Invoke-MeshAtlasTest @('preview','--glb',$target,'--compare',$asset,'--split','50','--output',$preview)
    }
    $proof=Get-Content -LiteralPath $receipt -Raw|ConvertFrom-Json -Depth 64
    $audit=Invoke-MeshAtlasTest @('inspect','--glb',$asset)
    $maps=Invoke-MeshAtlasTest @('model','compare-bake','--reference',$target,'--native',$asset)
    if ($maps.reference_sha256 -ne $digest -or $maps.native_sha256 -ne $proof.sha256 -or
        ($maps.reference_factors|ConvertTo-Json -Compress) -cne ($maps.native_factors|ConvertTo-Json -Compress)) {
        throw "Changed bake input, output or scalar material factors in $mode"
    }
    foreach ($group in 'covered','filled') {
        if (($maps.$group|ConvertTo-Json -Depth 6 -Compress) -cne ($proof.$group|ConvertTo-Json -Depth 6 -Compress)) {
            throw "Embedded maps differ from the $mode receipt in $group"
        }
    }
    if ($proof.target_sha256 -ne $digest -or $proof.volume_sampling -ne ($mode -eq 'volume') -or
        $proof.source_triangles -ne $observed.native_triangles -or $proof.output -ine $asset -or
        $proof.progress.items_done -ne $original.triangles -or $proof.progress.bytes_done -ne (Get-Item -LiteralPath $asset).Length -or
        $proof.sha256 -ne (Get-FileHash -LiteralPath $asset).Hash -or $proof.covered.texels -le 0 -or
        $proof.covered.texels+$proof.filled.texels -ne 1024*1024 -or $audit.review.Count) {throw "Invalid $mode bake receipt"}
    foreach ($key in 'bounds','vertices','triangles','double_sided','components','welded_vertices','euler_characteristic','uv_range','texture_size') {
        if (($audit.$key|ConvertTo-Json -Depth 6 -Compress) -cne ($original.$key|ConvertTo-Json -Depth 6 -Compress)) {
            throw "Changed $key in $mode"
        }
    }
    [pscustomobject]@{Mode=$mode;Covered=$proof.covered;Filled=$proof.filled;Sha256=$proof.sha256;ElapsedMs=$proof.progress.elapsed_ms}
}
if ($digest -ne (Get-FileHash -LiteralPath $target).Hash) {throw 'Target changed'}
