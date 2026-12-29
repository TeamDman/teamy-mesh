#Requires -Version 7.4
# A pair of native samplers followed by CPU replay of every step.
# -Operators additionally checks recorded activations and excludes the run from timing.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ConditioningRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$CascadeRun,
    [Parameter(Mandatory)][ValidateSet('cached','residual','packed','batched')][string]$Layout,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run,
    [switch]$TemporaryOutput,
    [switch]$CheckOnly,
    [switch]$Operators,
    [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if ($Resume -and $CheckOnly) {throw 'Choose resume or check-only'}
if ($Resume -and $Operators) {throw 'Operator checks need fresh complete activations. Use -CheckOnly to verify retained data.'}
$purpose=if ($Operators) {'activation'} else {'trial'}
$layoutName=$Layout.ToLowerInvariant()
$mode=@{cached='warp-cached-fma';residual='warp-device-fma';packed='warp-packed-fma';batched='warp-batched-fma'}[$layoutName]
$location=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$results=@()
foreach ($stage in 'shape1024','texture'){
    $steps=if ($stage -ceq 'texture'){12}else{4}
    $tag="$purpose-$Run-$layoutName-$stage"
    $folder=Join-Path $location "trace-stream-$tag"
    $parent=@{}
    if ($stage -ceq 'texture') {$parent.ShapeRun="$purpose-$Run-$layoutName-shape1024"}
    $resumeStage=$Resume -and (Test-Path -LiteralPath $folder)
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $location
    if (!$CheckOnly) {
        if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 23MB) {throw 'Wait for host memory'}
        for($i=0;$i -lt 3;$i++){
            $capacity=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage $stage
            if ($capacity.pending_mib) {throw "Pending GPU allocation before $stage"}
            if ($i -lt 2) {Start-Sleep -Seconds 2}
        }
    }
    $result=& (Join-Path $PSScriptRoot 'Test-TraceStream.ps1') -TraceRun $TraceRun -ConditioningRun $ConditioningRun -CascadeRun $CascadeRun -Stage $stage -Run $tag -Evaluation $mode -CheckOnly:$CheckOnly -Operators:$Operators -Resume:$resumeStage -TemporaryOutput:$TemporaryOutput @parent
    if (!$result -or $result.Values -ne 431008 -or $result.Equal -ne $result.Values -or
        $result.Through -ne $steps -or $result.After -lt 0 -or $result.After -ge $steps) {
        throw "Terminal mismatch for $mode $stage"
    }
    $checkpoint=Join-Path $folder ('{0}-{1:d2}.json' -f $stage,$steps)
    $proof=Get-Content -LiteralPath $checkpoint -Raw | ConvertFrom-Json -Depth 64
    $gpu=$proof.Report.gpu_stage
    if ($gpu.attention_cache_bytes -ne 124130304 -or $gpu.allocator_ceiling_mib -ne 5120) {throw 'Unexpected attention memory bounds'}
    $op=$proof.Report.PSObject.Properties['operators']
    $observed=0
    if ($Operators) {
        $required=if ($stage -eq 'texture') {90} else {66}
        if (!$op -or !$op.Value -or $op.Value.observations.Count -ne $required -or
            @($op.Value.observations | Where-Object { !$_.activation_equal }).Count) {
            throw "Expected $required identical full activation observations for $stage"
        }
        $observed=$required
    } elseif ($op -and $op.Value) {throw 'Timing samples cannot contain operator measurements'}
    $saved=Test-Path -LiteralPath (Join-Path $location "updates-$tag-$stage.json")
    $audit=@(& (Join-Path $PSScriptRoot 'Test-StepReplay.ps1') -TraceRun $TraceRun -SampleRun $tag -Stage $stage -Run $tag -TemporaryOutput:$TemporaryOutput -CheckOnly:($CheckOnly -or ($Resume -and $saved)) @parent)
    if ($audit.Count -ne $steps -or @($audit|Where-Object {$_.native_next_state -ne 0}).Count) {
        throw "Update mismatch for $stage"
    }
    $results+=[pscustomobject]@{
        Stage=$stage; Seconds=$result.Seconds; Samples=$gpu.board.samples; MinimumFreeMiB=$gpu.board.minimum_free_mib
        PeakReservedMiB=$result.PeakReservedMiB; VerifiedUpdates=$audit.Count; VerifiedActivations=$observed; ResumedAfter=$result.After
        SamplerMs=$proof.Report.progress.elapsed_ms; Terminal=$proof.Report.checkpoint.latent_sha256
    }
}
[pscustomobject]@{
    Run=$Run; Layout=$layoutName; Comparable=(!$Operators -and $results[0].ResumedAfter -eq 0 -and $results[1].ResumedAfter -eq 0)
    TotalSeconds=$results[0].Seconds+$results[1].Seconds; Stages=$results
}
