#Requires -Version 7.4
# Recheck a native BF16 VAE caddy run against two independent, isolated
# GPU captures. No model execution or claim about the postprocessed GLBs.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$DecoderRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$StepRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest

function Assert-MeshReplayAvailable {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
}

function Get-MeshParityResult([string]$Part, [string[]]$Options) {
    Assert-MeshReplayAvailable
    $file=Join-Path $scratch "parity-$Run-$Part.json"
    if (!$CheckOnly -and (Test-Path -LiteralPath $file)) {throw 'Choose a fresh run label'}
    $raw=& $mesh --output-format json model @Options
    if ($LASTEXITCODE) {throw "Failed to measure $Part"}
    if ($CheckOnly) {
        if ((Get-Content -LiteralPath $file -Raw).TrimEnd() -cne ($raw -join [Environment]::NewLine).TrimEnd()) {
            throw "$Part statistics changed"
        }
    } else {
        $raw|Set-Content -LiteralPath $file -Encoding utf8NoBOM
    }
    return $raw|ConvertFrom-Json -Depth 60
}

Assert-MeshReplayAvailable
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$scratch=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$worker=Join-Path $base "native-worker-$WorkerRun"
$probes=Join-Path $worker 'probes'
$trace=Join-Path $scratch "caddy-trace-$DecoderRun/capture"
$updates=Join-Path $scratch "caddy-trace-$StepRun/capture"
$test=Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1'
$null=& $test -Run $DecoderRun -CheckOnly -Decoders
$null=& $test -Run $StepRun -CheckOnly -SparseOperators -StepInputs
$proof=& (Join-Path $PSScriptRoot 'Test-NativeReplay.ps1') -WorkerRun $WorkerRun -TemporaryOutput:$TemporaryOutput
if ($proof.Backend -cnotin 'native-cuda-bf16-vae','native-cuda-session') {throw 'Choose the BF16 VAE worker'}
$a=Get-Content -LiteralPath "$trace/trace.json" -Raw|ConvertFrom-Json -Depth 64
$b=Get-Content -LiteralPath "$updates/trace.json" -Raw|ConvertFrom-Json -Depth 64
$expected=[ordered]@{
    'conditioning-512'='conditioning-512.f32'
    'conditioning-1024'='conditioning-1024.f32'
    structure='flow-Structure/step-12.f32'
    'occupancy-32'='occupancy-32.u8'
    shape512='flow-Shape512/step-04.f32'
    'occupancy-64'='decode-Cascade/occupancy-64.u8'
    shape1024='flow-Shape1024/step-04.f32'
    texture='flow-Texture/step-12.f32'
}
$i=0
foreach ($name in $expected.Keys) {
    $hash=(Get-FileHash -LiteralPath (Join-Path $probes $expected[$name])).Hash.ToLowerInvariant()
    foreach ($capture in $a,$b) {
        $part=$capture.parts[$i]
        if ($part.name -cne $name -or $part.sha256 -cne $hash) {throw "Different bytes in $name"}
    }
    $i++
}
$flow=Get-MeshParityResult 'endpoints' @('compare-trace','--reference',$trace,'--probes',$probes)
if (!$flow.cuda_flow -or $flow.native_precision -cne 'bf16' -or $flow.reference_glb_sha256 -cne $a.glb_sha256 -or
    $flow.tensors.Count -ne 7 -or $flow.grid_32.iou -ne 1 -or $flow.grid_64.iou -ne 1 -or
    $flow.grid_32.shared_cells -ne 3280 -or $flow.grid_64.shared_cells -ne 13469) {throw 'Unexpected latent comparison'}
foreach ($tensor in $flow.tensors) {
    if ($tensor.equal_values -ne $tensor.values -or $tensor.rmse -ne 0 -or $tensor.peak_absolute_error -ne 0) {
        throw "Differing values in $($tensor.name)"
    }
}
$steps=foreach ($stage in 'shape1024','texture') {
    & (Join-Path $PSScriptRoot 'Test-StepReplay.ps1') -TraceRun $StepRun -Stage $stage -Run $Run -WorkerRun $WorkerRun -TemporaryOutput:$TemporaryOutput -CheckOnly:$CheckOnly
}
if ($steps.Count -ne 16) {throw 'Missing update'}
foreach ($step in $steps) {
    if ($step.denoised -or $step.derivative -or $step.next_state -or $step.native_next_state) {
        throw "Different update at $($step.stage) $($step.step)"
    }
}
$vae=Get-MeshParityResult 'decode' @('compare','--capture',$trace,'--surface',"$probes/decode-Surface",'--appearance',"$probes/decode-Texture")
if (!$vae.passed -or !$vae.outputs_match -or $vae.matching_latents -ne 'both' -or
    $vae.native_precision -ne 'bf16' -or $vae.reference_device -ne 'cuda' -or $vae.shared_cells -ne 3481569 -or
    $vae.native_cells -ne $vae.shared_cells -or $vae.reference_cells -ne $vae.shared_cells -or
    ($vae.bit_differences -join ',') -cne '0,0,0,0' -or $vae.changed_diagonal_pairs -ne 0 -or
    !$vae.identical_indices -or $vae.reference_triangles -ne 6974194 -or $vae.native_triangles -ne $vae.reference_triangles -or
    $vae.positions.values -ne 10444707 -or $vae.materials.values -ne 20889414 -or
    $vae.positions.peak -ne 0 -or $vae.materials.peak -ne 0) {throw 'Pre-remesh decode mismatch'}
[pscustomobject]@{
    Run=$Run; Worker=$WorkerRun; InputsAndEndpoints=$expected.Count; FineAndTextureSteps=$steps.Count
    Cells=$vae.shared_cells; Triangles=$vae.native_triangles; PositionValues=$vae.positions.values
    MaterialValues=$vae.materials.values; NativeGlb=$proof.Model; ReferenceGlb=$a.glb_sha256
}
