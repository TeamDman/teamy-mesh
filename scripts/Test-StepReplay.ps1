#Requires -Version 7.4
# Recheck every sparse Euler update with retained synthetic receipts. CPU only.
[CmdletBinding(DefaultParameterSetName='Reference')]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory)][ValidateSet('shape1024','texture')][string]$Stage,
    [Parameter(Mandatory,ParameterSetName='Worker')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(ParameterSetName='Worker')][Parameter(ParameterSetName='Standalone')][switch]$TemporaryOutput,
    [Parameter(Mandatory,ParameterSetName='Standalone')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$SampleRun,
    [Parameter(ParameterSetName='Standalone')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ShapeRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
$Stage=$Stage.ToLowerInvariant()
$texture=$Stage -eq 'texture'
$count=if($texture){12}else{4}
$seed=if($texture){43}else{42}
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$base=Join-Path $scratch "caddy-trace-$TraceRun/capture"
$samples=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:($TemporaryOutput -and [bool]$SampleRun)
$record=Join-Path $samples "updates-$Run-$Stage.json"
if (!$CheckOnly -and (Test-Path -LiteralPath $record)){throw 'Use a new measurement label'}
if ($ShapeRun -and !$texture){throw 'Shape conditioning applies only to texture'}
$trace=Get-Content -LiteralPath "$base/trace.json" -Raw|ConvertFrom-Json -Depth 60
if ($trace.parts.Count -ne 18) {throw 'Use a capture with -SparseOperators -StepInputs'}
$expr=@('--output-format','json','model','compare-trace','--reference',$base)
$parent=@()
$folder=$null
if ($WorkerRun){
    $folderRoot=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
    $root=Join-Path $folderRoot "native-worker-$WorkerRun/probes"
    $folder=Join-Path $root "flow-$Stage"
    if($texture){$parent=@('--shape-checkpoint',(Join-Path $root 'flow-Shape1024/step-04.json'))}
} elseif($SampleRun){
    $folder=Join-Path $samples "trace-stream-$SampleRun/$Stage"
    if($ShapeRun){$parent=@('--shape-checkpoint',(Join-Path $samples "trace-stream-$ShapeRun/shape1024/step-04.json"))}
}
$choice=@('--updates',$Stage)
if($folder){$choice+=@('--native-steps',$folder)}
$raw=& $mesh @expr @choice @parent
if ($LASTEXITCODE){throw "Cannot replay $Stage"}
$receipt=$raw|ConvertFrom-Json -Depth 60
if ($receipt.stage -cne $Stage -or $receipt.seed -ne $seed -or $receipt.steps.Count -ne $count -or
    $receipt.reference_glb_sha256 -cne $trace.glb_sha256 -or [bool]$receipt.shape_input -ne [bool]$parent.Count) {
    throw 'Unexpected measurement identity'
}
$fields='denoised','derivative','next_state','fused_denoised','reciprocal_derivative','fused_next_state'
if ($folder){
    $fields+='native_next_state'
    $descriptor=Join-Path $folder ('step-{0:00}.json' -f $count)
    $tail=& $mesh @expr --checkpoint $descriptor @parent
    if ($LASTEXITCODE) {throw "Cannot read $Stage terminal checkpoint"}
    $other=($tail|ConvertFrom-Json -Depth 60).values
    $stats=$receipt.steps[-1].native_next_state
    foreach ($key in 'values','equal_values','rmse','peak_absolute_error','mean_absolute_error'){
        if($stats.$key -ne $other.$key){throw "Trajectory disagrees with terminal comparison ($key)"}
    }
}
$previous=1.0
for($i=0;$i -lt $count;$i++){
    $row=$receipt.steps[$i]
    if ($row.completed -ne $i+1 -or $row.schedule.sigma -ne $previous -or $row.schedule.guidance -ne 1 -or
        $row.schedule.next_sigma -ge $row.schedule.sigma -or $row.schedule.next_sigma -lt 0) {throw "Invalid schedule at index $i"}
    $previous=$row.schedule.next_sigma
    foreach($name in $fields){
        $metric=$row.$name
        if ($metric.values -ne 431008 -or $metric.equal_values -lt 0 -or $metric.equal_values -gt 431008 -or
            ![double]::IsFinite($metric.rmse) -or ![double]::IsFinite($metric.peak_absolute_error) -or
            $metric.rmse -lt 0 -or $metric.peak_absolute_error -lt $metric.rmse -or
            (($metric.equal_values -eq 431008) -ne ($metric.peak_absolute_error -eq 0))) {
            throw "Invalid $name at index $i"
        }
    }
    if ($folder){
        $payload=Join-Path $folder ('step-{0:00}.f32' -f ($i+1))
        if ($row.native.completed -ne $i+1 -or $row.native.latent_sha256 -ne (Get-FileHash -LiteralPath $payload).Hash) {
            throw "Native checkpoint identity mismatch at $i"
        }
    } elseif ($row.native -or $row.native_next_state) {throw 'Unexpected native comparison'}
}
if ($previous -ne 0) {throw 'Incomplete schedule'}
if ($CheckOnly){
    if ((Get-Content -LiteralPath $record -Raw).TrimEnd() -cne ($raw -join [Environment]::NewLine).TrimEnd()) {
        throw "Saved $Stage replay changed"
    }
} else {
    $raw | Set-Content -LiteralPath $record -Encoding utf8NoBOM
}
foreach ($row in $receipt.steps){
    $line=[ordered]@{stage=$Stage;step=$row.completed}
    foreach($name in $fields){$line[$name]=431008-$row.$name.equal_values}
    [pscustomobject]$line
}
