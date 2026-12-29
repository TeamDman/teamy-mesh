#Requires -Version 7.4
# One fixed sparse sampler using bounded activation pages. Run inside a dedicated PowerShell session.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ConditioningRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$CascadeRun,
    [Parameter(Mandatory)][ValidateSet('shape1024','texture')][string]$Stage,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [ValidateRange(0,12)][int]$Through=0,
    [ValidateSet('warp-stream','warp-padded','warp-fixed','warp-fixed-fma','warp-cached-fma','warp-device-fma','warp-packed-fma','warp-batched-fma')][string]$Evaluation='warp-stream',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ShapeRun,
    [switch]$TemporaryOutput,
    [switch]$Operators,
    [switch]$Resume,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$Stage=$Stage.ToLowerInvariant()
$Evaluation=$Evaluation.ToLowerInvariant()
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$outputRoot=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$folder=Join-Path $outputRoot "trace-stream-$Run"
$out=Join-Path $folder $Stage
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -CheckOnly -Run $TraceRun -Executable $mesh -SparseOperators:$Operators
$reference=(Resolve-Path -LiteralPath (Join-Path $scratch "caddy-trace-$TraceRun/capture")).Path
$trace=Get-Content -LiteralPath "$reference/trace.json" -Raw|ConvertFrom-Json -Depth 64
$hashes=@{}
foreach ($part in $trace.parts) { $hashes[$part.name]=$part.sha256 }
$weights=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw|ConvertFrom-Json
$plans=& $mesh --output-format json model schedule --variant turbo --seed 42 |ConvertFrom-Json -Depth 64
if ($LASTEXITCODE -or $plans.Count -ne 4) {throw 'Invalid Turbo schedule'}
$plan=$plans|Where-Object stage -eq $Stage
$total=$plan.steps.Count
if ($Through -gt $total) {throw 'Requested step is past the end of this stage'}
$last=if($Through){$Through}else{$total}
$condition=Join-Path $scratch "trace-condition-$ConditioningRun/conditioning-1024.f32"
$mask=Join-Path $scratch "trace-cascade-$CascadeRun/occupancy-64.u8"
function Confirm-MeshStreamFile([string]$File,[int]$Length,[string]$Digest) {
    $item=Get-Item -LiteralPath $File
    if ($item.LinkType -or $item.Length -ne $Length -or (Get-FileHash -LiteralPath $File).Hash -ne $Digest) {
        throw "Invalid $($item.Name) data for $Stage"
    }
}
Confirm-MeshStreamFile $condition (4101*1024*4) $hashes['conditioning-1024']
Confirm-MeshStreamFile $mask 262144 $hashes['occupancy-64']
$shapeHash=$null
$options=@('--stage',$Stage,'--variant','turbo','--precision','bf16','--seed','42','--conditioning',$condition,
    '--occupancy',$mask,'--output',$out,'--cuda','--evaluation',$Evaluation,'--until',"$last")
if ($Operators) {
    if ($Resume -or $last -ne $total) {throw 'Operator capture requires a complete fresh trajectory'}
    $options+=@('--operators',$reference)
}
$parentArgs=@()
if ($ShapeRun) {
    if ($Stage -ne 'texture') {throw 'Only texture accepts -ShapeRun'}
    $parent=Join-Path $outputRoot "trace-stream-$ShapeRun/shape1024/step-04.json"
    $entry=Get-Item -LiteralPath $parent
    if ($entry.LinkType -or $entry.Length -gt 8192) {throw 'Invalid native shape descriptor'}
    $previous=Get-Content -LiteralPath $parent -Raw | ConvertFrom-Json
    if (!$previous.cuda -or $previous.stage -ne 'shape1024' -or $previous.completed -ne 4 -or
        $previous.evaluation -cne $Evaluation -or $previous.occupancy_sha256 -ne $hashes['occupancy-64'] -or
        $previous.conditioning_sha256 -ne $hashes['conditioning-1024'] -or $previous.weights_sha256 -ne $weights.turbo.sha256) {
        throw 'Expected a matching native shape parent'
    }
    $shapeHash=$previous.latent_sha256
    $source=[IO.Path]::ChangeExtension($parent,'f32')
    Confirm-MeshStreamFile $source (13469*128) $shapeHash
    $options+=@('--shape',$source)
    $parentArgs+=@('--shape-checkpoint',$parent)
} elseif ($Stage -eq 'texture') {
    $shapeHash=$hashes.shape1024
    $options+=@('--shape',"$reference/shape1024.f32")
}
function Read-MeshStreamStep([int]$Number) {
    $path=Join-Path $out ('step-{0:d2}.json' -f $Number)
    $item=Get-Item -LiteralPath $path
    if ($item.LinkType -or $item.Length -gt 8192) {throw 'Unexpected step descriptor'}
    $saved=Get-Content -LiteralPath $path -Raw|ConvertFrom-Json
    if (!$saved.cuda -or $saved.format -ne 3 -or $saved.evaluation -cne $Evaluation -or $saved.stage -cne $Stage -or
        $saved.variant -cne 'turbo' -or $saved.precision -cne 'bf16' -or $saved.seed -ne $plan.seed -or
        $saved.completed -ne $Number -or $saved.tokens -ne 13469 -or $saved.weights_sha256 -ne $weights.turbo.sha256 -or
        $saved.conditioning_sha256 -ne $hashes['conditioning-1024'] -or $saved.occupancy_sha256 -ne $hashes['occupancy-64'] -or
        $saved.shape_sha256 -ne $shapeHash) {throw "Wrong $Stage step $Number"}
    Confirm-MeshStreamFile ([IO.Path]::ChangeExtension($path,'f32')) (13469*128) $saved.latent_sha256
    $saved
}
if ($Resume -or $CheckOnly) {
    $item=Get-Item -LiteralPath $folder
    if ($item.LinkType -or !$item.PSIsContainer) {throw 'Expected a private run directory'}
} else {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    $null=New-Item -ItemType Directory -Path $folder
}
$after=0
if (Test-Path -LiteralPath $out) {
    $item=Get-Item -LiteralPath $out
    if ($item.LinkType -or !$item.PSIsContainer) {throw 'Expected a stage directory'}
    for ($i=1;$i -le $last;$i++) {
        if (!(Test-Path -LiteralPath (Join-Path $out ('step-{0:d2}.json' -f $i)))) {break}
        $null=Read-MeshStreamStep $i
        $after=$i
    }
}
$descriptor=Join-Path $out ('step-{0:d2}.json' -f $last)
$receipt=Join-Path $folder ('{0}-{1:d2}.json' -f $Stage,$last)
if ($after -lt $last) {
    if ($CheckOnly -or (Test-Path -LiteralPath $receipt)) {throw 'Missing streamed output or pre-existing receipt'}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 16MB) {throw 'Need 16 GiB host RAM'}
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda
    if ($after) { $options+=@('--resume',(Join-Path $out ('step-{0:d2}.json' -f $after))) }
    $admission=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage $Stage
    Write-Host "Running guarded $Stage through $last of $total after $after steps with $($admission.free_mib) MiB free"
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $raw=& $native --output-format json model sample @options
    $timer.Stop()
    if ($LASTEXITCODE) {throw "Streamed $Stage failed"}
    $report=$raw|ConvertFrom-Json -Depth 64
    if ($report.resumed_after -ne $after) {throw 'Unexpected initial step'}
    [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;Admission=$admission;Report=$report;ConditioningRun=$ConditioningRun;CascadeRun=$CascadeRun}|
        ConvertTo-Json -Depth 72|Set-Content -LiteralPath $receipt -Encoding utf8NoBOM
}
for ($i=1;$i -le $last;$i++) { $checkpoint=Read-MeshStreamStep $i }
$log=Get-Content -LiteralPath $receipt -Raw|ConvertFrom-Json -Depth 72
$report=$log.Report
$device=$report.gpu_stage
if ($Evaluation -eq 'warp-batched-fma' -and $device.attention_layout -cne 'batched') {throw 'Missing batched attention layout'}
if ($Evaluation -in 'warp-device-fma','warp-packed-fma','warp-batched-fma') {
    if (!$device.PSObject.Properties['residual_page_bytes'] -or $device.residual_page_bytes -ne 13469*1536*2 -or
        $device.attention_cache_bytes -ne 3*$device.residual_page_bytes -or
        $device.peak_allocated_bytes -lt $device.attention_cache_bytes+$device.residual_page_bytes) {
        throw 'Wrong resident activation payload or allocation peak'
    }
} elseif ($device.PSObject.Properties['residual_page_bytes'] -and $device.residual_page_bytes) {
    throw 'Unexpected resident page in the CPU-staged control'
}
& (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device -Admission $log.Admission -RequireLimit
if ($log.Seconds -le 0 -or $log.ConditioningRun -cne $ConditioningRun -or $log.CascadeRun -cne $CascadeRun -or
    $report.resumed_after -lt 0 -or $report.resumed_after -ge $last -or $report.complete -ne ($last -eq $total) -or
    $report.progress.items_done -ne ($last-$report.resumed_after)*30 -or $report.progress.bytes_done -ne ($last-$report.resumed_after)*13469*128 -or
    !$log.Admission.eligible -or $device.stage -ne $Stage -or $device.allocator_ceiling_mib -gt 5120 -or
    ($report.checkpoint|ConvertTo-Json -Depth 32 -Compress) -cne ($checkpoint|ConvertTo-Json -Depth 32 -Compress) -or
    ($report.schedule|ConvertTo-Json -Depth 32 -Compress) -cne ($plan|ConvertTo-Json -Depth 32 -Compress)) {
    throw "Mismatched streamed $Stage receipt"
}
if ($Operators) {
    $ops=$report.operators
    $part=$trace.parts|Where-Object name -eq "$Stage-operators"
    if ($ops.reference_glb_sha256 -ne $trace.glb_sha256 -or $ops.reference_operators_sha256 -ne $part.sha256 -or
        $ops.observations.Count -ne $part.shape[0] -or $report.resumed_after -ne 0) {
        throw 'Missing sparse observation rows'
    }
    $different=0
    foreach ($row in $ops.observations) {
        if ($row.reference_batch -ne 1 -or $row.image_slot -ne 0 -or $row.step -lt 1 -or $row.step -gt $total -or
            $row.comparison.values -ne 1024 -or $null -eq $row.activation_equal -or
            ($row.comparison.name -in 'self-heads','cross-heads' -and $row.attention_backend -cne 'warp-21')) {
            throw 'Unexpected sparse operator measurement'
        }
        if (!$row.activation_equal) {$different++}
    }
    Write-Host "Compared $($ops.observations.Count) complete activations. $different differed. Exclude this run from benchmarks."
} elseif ($report.PSObject.Properties['operators'] -and $report.operators) { throw 'Specify -Operators to verify the instrumented pass' }
$comparison=$null
if ($last -eq $total) {
    $reading=& $mesh --output-format json model compare-trace --reference $reference --checkpoint $descriptor @parentArgs
    if ($LASTEXITCODE) {throw "Could not compare $Stage"}
    $measured=$reading|ConvertFrom-Json -Depth 64
    $comparison=$measured.values
    if ($ShapeRun) {
        if ($measured.shape_input.checkpoint.latent_sha256 -ne $shapeHash -or
            $measured.shape_input.reference_sha256 -ne $hashes.shape1024 -or
            $measured.shape_input.rounded_bf16.values -ne 431008) {throw 'Texture parent comparison missing'}
        Write-Host "Native shape parent $ShapeRun. Identical bf16 input components $($measured.shape_input.rounded_bf16.equal_values)/431008."
    }
    $stats=Join-Path $folder "$Stage.metrics.json"
    if (Test-Path -LiteralPath $stats) {
        if ((Get-Content $stats -Raw).TrimEnd() -cne ($reading -join [Environment]::NewLine).TrimEnd()) {throw "Changed $Stage comparison"}
    } elseif (!$CheckOnly) {
        $reading|Set-Content -LiteralPath $stats -Encoding utf8NoBOM
    } else {throw "No comparison for $Stage"}
}
[pscustomobject]@{
    Stage=$Stage;After=$report.resumed_after;Through=$last;Total=$total;Seconds=$log.Seconds;PeakReservedMiB=$device.peak_reserved_bytes/1MB
    Values=${comparison}?.values;Equal=${comparison}?.equal_values;Rms=${comparison}?.rmse;PeakError=${comparison}?.peak_absolute_error
}
