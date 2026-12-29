#Requires -Version 7.4
# Explicit GPU qualification. Use only the existing synthetic caddy, a quiet
# machine, and the pinned local container. No visible windows or service changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory,ParameterSetName='Generate')][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [Parameter(Mandatory,ParameterSetName='Check')][switch]$CheckOnly,
    [switch]$Operators,
    [switch]$SparseOperators,
    [switch]$StepInputs,
    [switch]$Decoders,
    [switch]$DecoderLayers,
    [switch]$Contour,
    [switch]$Partition,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$DecoderRun,
    [switch]$TemporaryDecoders,
    [switch]$TemporaryOutput,
    [string]$Executable,
    [string]$Fixture=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/caddy-input/input.png')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if ($TemporaryDecoders -and !$DecoderRun) {throw 'Choose a decoder capture'}
if ($Partition -and (!$Contour -or (!$CheckOnly -and !$DecoderRun))) {throw 'Use -Partition with -Contour and -DecoderRun'}
if ($DecoderRun -and !$Contour) {throw 'Use -DecoderRun only with -Contour'}
if ($StepInputs -and !$SparseOperators) {throw 'Use -StepInputs with -SparseOperators'}
if (([int]$Operators.IsPresent + [int]$SparseOperators.IsPresent + [int]$Decoders.IsPresent + [int]$DecoderLayers.IsPresent + [int]$Contour.IsPresent) -gt 1) {throw 'Use only one diagnostic at a time'}
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
$Fixture=(Resolve-Path -LiteralPath $Fixture).Path
$known=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
if ((Get-Item -LiteralPath $Fixture).LinkType -or (Get-FileHash -LiteralPath $Fixture).Hash -ne $known.source) {
    throw 'Use the qualified synthetic caddy only'
}
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$root=Join-Path $base "caddy-trace-$Run"
function Invoke-MeshTraceTest([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $json=& $Executable --output-format json @Arguments
    if ($LASTEXITCODE) {throw "Mesh failed during $Arguments"}
    $json | ConvertFrom-Json -Depth 64
}
$capture=Join-Path $root 'capture'
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshReferenceHost.ps1') -ReferenceMachine $ReferenceMachine
    if (Test-Path -LiteralPath $root) {throw 'Use an unused run ID'}
    $oldHome=$env:TEAMY_MESH_HOME
    try {
        $selector=@('--variant','turbo','--exporter','hybrid')
        if ($DecoderRun) {
            $decoderRoot=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryDecoders
            $raw=Join-Path $decoderRoot "caddy-trace-$DecoderRun/capture"
            $selector=@('--reference-export')
        }
        $initial=Invoke-MeshTraceTest model admission @selector
        if (!$initial.eligible -or $initial.pending_mib) {throw "Defer. Pending $($initial.pending_mib) MiB. $($initial.reason)"}
        $null=New-Item -ItemType Directory -Path $root
        $env:TEAMY_MESH_HOME=Join-Path $root 'profile'
        $null=Invoke-MeshTraceTest config set --machine $ReferenceMachine
        if (!$DecoderRun) { $null=Invoke-MeshTraceTest config validate --variant turbo }
        $budget=Invoke-MeshTraceTest model admission @selector
        if ($DecoderRun -and ($budget.required_free_mib -ne 7717 -or $budget.allocator_ceiling_mib -ne 3072 -or
            $budget.export_peak_incremental_mib -ne 1075 -or $budget.safety_mib -lt 2048)) {
            throw 'Wrong export-only allocation envelope'
        }
        $budget |ConvertTo-Json |Set-Content -LiteralPath "$root/admission.json"
        if (!$budget.eligible) {throw $budget.reason}
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        $command=@('model','trace','--image',$Fixture,'--output',$capture)
        if ($DecoderLayers) { $command+='--capture','decoder-layers' }
        if ($Contour) { $command+='--capture','contour' }
        if ($Partition) { $command+='--partition' }
        if ($DecoderRun) { $command+='--decoders',$raw }
        if ($Decoders) { $command+='--capture','decoders' }
        if ($Operators) { $command+='--operators' }
        if ($SparseOperators) { $command+='--sparse-operators' }
        if ($StepInputs) { $command+='--step-inputs' }
        $result=Invoke-MeshTraceTest @command
        if ($result.source_sha256 -ne $known.source) {throw 'Unexpected capture source'}
    } finally {
        $env:TEAMY_MESH_HOME=$oldHome
    }
}
$report=Get-Content -LiteralPath "$capture/trace.json" -Raw|ConvertFrom-Json -Depth 64
$manifest=Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json')
if ($report.image_id -cne 'f9bcc7bf7b9bf2e6bfadb650b39e89d2e4fb3845ae041bd203dadfc598452c0f' -or
    $report.source_sha256 -ne $known.source -or $manifest.Hash -ne $report.weights_manifest_sha256 -or
    $report.settings.variant -ne 'turbo' -or $report.settings.seed -ne 42 -or $report.settings.exporter -ne 'hybrid' -or
    $report.settings.triangles -ne 20000 -or $report.settings.resolution -ne 1024 -or
    $report.settings.remesh -ne 128 -or $report.settings.texture -ne 1024 -or
    $report.gpu_stages.stage -notcontains 'export') {
    throw 'Trace recipe does not match the pinned synthetic workload'
}
$replay=$report.PSObject.Properties['replayed_decoders_sha256']
if ($replay -and $replay.Value) {
    if ($replay.Value -cne '3f755f4904eea426fe0b4f9b946664213d7ea4ea8f858704ea3e2d74beff9514' -or
        $report.parts.Count -notin 20,30 -or
        ($report.gpu_stages.stage -join ',') -cne 'export,remesh,simplify,uv_unwrap,bake,encode_write' -or
        $report.gpu_stages[0].board.minimum_uncommitted_mib -lt 2048 -or
        @($report.gpu_stages|Where-Object { $_.allocator_ceiling_mib -ne 3072 -or $_.peak_reserved_bytes -gt 3072MB }).Count) {
        throw 'Unqualified export-only evidence'
    }
} elseif ($DecoderRun -or $report.gpu_stages.stage -notcontains 'loading models') {
    throw 'Missing load or replay evidence'
}
$expected='conditioning-512','conditioning-1024','structure','occupancy-32','shape512','occupancy-64','shape1024','texture'
if ($Contour -and $report.parts.Count -notin 20,30) {throw 'Missing contour observations'}
if ($Partition -and $report.parts.Count -ne 30) {throw 'Missing partition observations'}
if ($report.parts.Count -in 20,30) {
    $expected+='contour-frame','contour-voxels','contour-corners','contour-distance'
    foreach ($group in 'dual','split','remesh','reduced') { $expected+="$group-points","$group-indices" }
    if (($report.parts[19].shape -join 'x') -ne '20000x3') {throw 'Unexpected contour reduction'}
}
if ($report.parts.Count -eq 30) {
    if (!$replay -or !$replay.Value) {throw 'Partition requires a decoder replay'}
    $expected+='partition-frame','shell-points','shell-closest','tet-sites','tet-cells-indices','tet-neighbors-indices'
    $expected+='tet-flags','cut-neighbors-indices','cut-capacity','cut-terminals'
    $widths=4,3,3,3,4,4,4,4,4,3
    for ($n=20;$n -lt 30;$n++) {
        $item=$report.parts[$n]
        $kind=if ($n -in 24,25,27){'torch.int32'}elseif ($n -eq 23){'torch.float64'}else{'torch.float32'}
        $step=if ($n -eq 23){8}else{4}
        if ($item.shape.Count -ne 2 -or $item.shape[0] -lt 1 -or $item.shape[0] -gt 1000000 -or
            $item.shape[1] -ne $widths[$n-20] -or $item.dtype -cne $kind -or $item.size -ne $item.shape[0]*$item.shape[1]*$step) {
            throw 'Unexpected partition tensor'
        }
    }
}
if ($Decoders -and $report.parts.Count -ne 33) {throw 'Missing decoder observations'}
if ($report.parts.Count -eq 33) {
    $expected+='guide-0','guide-1','guide-2','guide-3','cells'
    foreach ($group in 'vertex','triangle','material') {
        $pages=if ($group -eq 'vertex') {4} else {8}
        for ($index=0;$index -lt $pages;$index++) { $expected+="$group-$index" }
    }
}
if ($Operators -and $report.parts.Count -ne 9) {throw 'Missing structure observations'}
if ($StepInputs -and $report.parts.Count -ne 18) {throw 'Missing step inputs'}
$layerReport=$report.parts.Count -eq 10 -and $report.parts[8].name -ceq 'surface-layers'
if ($DecoderLayers -and !$layerReport) {throw 'Missing decoder layer observations'}
if ($SparseOperators -and ($report.parts.Count -notin 10,18 -or $layerReport)) {throw 'Missing high-resolution observations'}
if ($layerReport) {
    $expected+='surface-layers','texture-layers'
    foreach($i in 8,9){
        $part=$report.parts[$i]
        if (($part.shape -join 'x') -cne '204x36' -or $part.dtype -cne 'torch.float32' -or $part.size -ne 204*36*4){throw 'Unexpected decoder layer packet'}
    }
} elseif ($report.parts.Count -in 10,18) {
    $expected+='shape1024-operators','texture-operators'
    foreach ($i in 8,9) {
        $matrix=$report.parts[$i]
        $rows=if ($i -eq 8){66}else{90}
        if (($matrix.shape -join 'x') -cne "$($rows)x1160" -or $matrix.dtype -cne 'torch.float32' -or
            $matrix.size -ne $rows*1160*4) { throw 'Unexpected sparse observation layout' }
    }
}
if ($report.parts.Count -eq 18) {
    $expected+='shape1024-state-01','shape1024-euler-01','texture-state-01','texture-euler-01','texture-state-05','texture-euler-05','texture-state-09','texture-euler-09'
    foreach ($i in 10..17) {
        $chunk=$report.parts[$i]
        if (($chunk.shape -join 'x') -cne '4x2x32x13469' -or $chunk.dtype -cne 'torch.float32' -or $chunk.size -ne 4*2*32*13469*4) {
            throw 'Unexpected Euler packet'
        }
    }
}
if ($report.parts.Count -eq 9) {
    $expected+='structure-operators'
    $matrix=$report.parts[8]
    if (($matrix.shape -join 'x') -notin '90x1031','90x1160' -or $matrix.dtype -cne 'torch.float32' -or
        $matrix.size -ne 90*$matrix.shape[1]*4) { throw 'Unexpected structure observation layout' }
}
if ($report.parts.Count -ne $expected.Count) {throw 'Incorrect number of synthetic frames'}
for($i=0;$i -lt $expected.Count;$i++){
    $part=$report.parts[$i]
    $name=$expected[$i]
    if ($part.name -cne $name -or $part.torch_version -cne '2.11.0+cu128') {throw 'Unexpected part or runtime'}
    $extension=if ($name -eq 'tet-sites'){'f64'}elseif ($name.StartsWith('occupancy-') -or $name.StartsWith('guide-')){'u8'}
        elseif ($name.StartsWith('triangle-') -or $name -in 'cells','contour-corners','contour-voxels' -or $name.EndsWith('-indices')){'u32'}else{'f32'}
    $file=Get-Item -LiteralPath "$capture/$name.$extension"
    if ($file.LinkType -or $file.Length -ne $part.size -or $file.Length -gt 17MB -or (Get-FileHash -LiteralPath $file.FullName).Hash -ne $part.sha256){
        throw "Trace packet integrity failure for $name"
    }
    [pscustomobject]@{Name=$name;Shape=$part.shape -join 'x';Type=$part.dtype;Bytes=$part.size;Hash=$part.sha256}
}
$audit=Invoke-MeshTraceTest inspect --glb "$capture/model.glb"
if ((Get-FileHash -LiteralPath "$capture/model.glb").Hash -ne $report.glb_sha256 -or $audit.triangles -ne 20000 -or
    $audit.embedded_maps.Count -ne 2 -or $audit.texture_size[0] -ne 1024) {throw 'Trace GLB read-back mismatch'}
Write-Host "Qualified trace framing and read-back in $capture. Exclude instrumented runs from benchmarks."
