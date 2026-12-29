#Requires -Version 7.4
# Direct native evaluation on the exact production conditioning and grid.
# A dedicated shell is required. No original files or profiles are altered.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [Parameter(Mandatory)][ValidateSet('f32','bf16')][string]$Precision,
    [ValidateSet('structure','shape512','shape1024','texture')][string[]]$Stages=@('structure','shape512'),
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ConditioningRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$GridRun,
    [switch]$Operators,
    [switch]$AttentionStudy,
    [switch]$WarpStudy,
    [ValidateSet('standard','cuda-clock','paired','full-attention','warp','warp-mlp','warp-euler','warp-spatial','warp-frequency','warp-euler-fma','warp-spatial-fma')][string]$Evaluation='standard',
    [switch]$Resume,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$folder=Join-Path $scratch "trace-flow-$Run"
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
if ($Operators -and ($Stages -notcontains 'structure' -or $Resume)) {
    throw 'Operator comparison requires a fresh structure pass or -CheckOnly'
}
$Evaluation=$Evaluation.ToLowerInvariant()
$experimental=$Evaluation -ne 'standard'
$spatial=$Evaluation -in 'warp-spatial','warp-frequency','warp-spatial-fma'
$coarse=($Evaluation -in 'warp-euler','warp-euler-fma' -or $spatial) -and $Stages.Count -eq 1 -and $Stages[0] -eq 'shape512'
if ($spatial -and !$coarse) {throw 'Sparse rotary comparisons require shape512'}
if ($experimental -and ((!$Operators -and !$coarse) -or $Precision -ne 'bf16' -or $Stages.Count -ne 1 -or $Resume)) {
    throw 'Use one fresh bfloat16 structure control with -Operators or the pinned shape512 pass'
}
if ($WarpStudy -and $AttentionStudy) {throw 'Choose one attention study'}
if (($AttentionStudy -or $WarpStudy) -and $Evaluation -ne 'full-attention') {throw 'Use -Evaluation full-attention for the attention study'}
$null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -CheckOnly -Run $TraceRun -Executable $mesh -Operators:$Operators
$reference=(Resolve-Path -LiteralPath (Join-Path $scratch "caddy-trace-$TraceRun/capture")).Path
$trace=Get-Content -LiteralPath "$reference/trace.json" -Raw|ConvertFrom-Json -Depth 64
$plans=& $mesh --output-format json model schedule --variant turbo --seed 42|ConvertFrom-Json -Depth 64
if ($LASTEXITCODE -or $plans.Count -ne 4) {throw 'Missing the Turbo schedule'}
$Precision=$Precision.ToLowerInvariant()
if ($CheckOnly -or $Resume) {
    $item=Get-Item -LiteralPath $folder
    if (!$item.PSIsContainer -or $item.LinkType) {throw 'Expected an existing private run'}
} else {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    $null=New-Item -ItemType Directory -Path $folder
}
if (!$CheckOnly) {
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda
}
function Confirm-MeshTraceCheckpoint([string]$Path,[int]$Number) {
    $header=Get-Item -LiteralPath $Path
    $payload=Get-Item -LiteralPath ([IO.Path]::ChangeExtension($Path,'f32'))
    if ($header.LinkType -or $header.Length -gt 8192 -or $payload.LinkType -or $payload.Length -gt 4MB) {throw 'Unexpected step files'}
    $item=Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    $expectedFormat=if($experimental){3}else{2}
    $mode=if($item.PSObject.Properties['evaluation']){$item.evaluation}else{'standard'}
    if (!$item.cuda -or $item.format -ne $expectedFormat -or $mode -cne $Evaluation -or $item.stage -cne $stage -or $item.completed -ne $Number -or
        $item.seed -ne $plan.seed -or $item.variant -cne 'turbo' -or $item.precision -cne $Precision -or
        $item.tokens -ne $expected -or $item.conditioning_sha256 -ne $conditioning.sha256 -or
        $item.occupancy_sha256 -ne $maskHash -or $item.shape_sha256 -ne $shapeHash -or
        $payload.Length -ne $expected*128 -or $item.latent_sha256 -ne (Get-FileHash -LiteralPath $payload.FullName).Hash) {
        throw "Mismatched $stage step $Number"
    }
}
foreach($selected in $Stages) {
    $stage=$selected.ToLowerInvariant()
    $plan=$plans|Where-Object stage -eq $stage
    $last=$plan.steps.Count
    $descriptor='step-{0:d2}.json' -f $last
    $tokens=$trace.parts|Where-Object name -eq $stage
    $expected=if($stage -eq 'structure'){4096}else{$tokens.shape[2]}
    if ($expected -gt 13422) {throw "The capture needs $expected tokens for $stage. The guarded CUDA flow allows 13422."}
    $side=if ($stage -in 'structure','shape512'){512}else{1024}
    $conditioning=$trace.parts|Where-Object name -eq "conditioning-$side"
    $image="$reference/conditioning-$side.f32"
    if ($ConditioningRun) {
        $image=Join-Path $scratch "trace-condition-$ConditioningRun/conditioning-$side.f32"
        $item=Get-Item -LiteralPath $image
        if ($item.LinkType -or $item.Length -ne $conditioning.size -or
            (Get-FileHash -LiteralPath $image).Hash -ne $conditioning.sha256) {throw 'Native encoder did not match the isolated inputs'}
    }
    if ($GridRun -and $stage -ne 'shape512') {throw 'Use -GridRun for shape512 only'}
    $out=Join-Path $folder $stage
    $options=@('--stage',$stage,'--variant','turbo','--precision',$Precision,'--seed','42','--conditioning',$image,'--output',$out,'--cuda')
    if ($Operators -and $stage -eq 'structure') {$options+=@('--operators',$reference)}
    if ($experimental) { $options+=@('--evaluation',$Evaluation) }
    if ($AttentionStudy) { $options+='--attention-study' }
    if ($WarpStudy) { $options+='--warp-study' }
    $maskHash=$null
    $shapeHash=$null
    if ($stage -ne 'structure') {
        $mask=if ($stage -eq 'shape512'){32}else{64}
        $grid="$reference/occupancy-$mask.u8"
        $maskHash=($trace.parts|Where-Object name -eq "occupancy-$mask").sha256
        if ($GridRun) {
            $grid=Join-Path $scratch "trace-grid-$GridRun/occupancy-32.u8"
            $item=Get-Item -LiteralPath $grid
            if ($item.LinkType -or $item.Length -ne 32768 -or
                (Get-FileHash -LiteralPath $grid).Hash -ne $maskHash) {throw 'Native grid does not match the isolated coordinates'}
        }
        $options+=@('--occupancy',$grid)
    }
    if ($stage -eq 'texture') {
        $options+=@('--shape',"$reference/shape1024.f32")
        $shapeHash=($trace.parts|Where-Object name -eq 'shape1024').sha256
    }
    $after=0
    if (Test-Path -LiteralPath $out) {
        $dir=Get-Item -LiteralPath $out
        if ($dir.LinkType -or !$dir.PSIsContainer -or !($Resume -or $CheckOnly)) {throw "Existing output for $stage"}
        for ($i=1;$i -le $last;$i++) {
            $path=Join-Path $out ('step-{0:d2}.json' -f $i)
            if (!(Test-Path -LiteralPath $path)){break}
            Confirm-MeshTraceCheckpoint $path $i
            $after=$i
        }
        if ($after -gt 0 -and $after -lt $last) {
            $options+=@('--resume',(Join-Path $out ('step-{0:d2}.json' -f $after)))
        }
    }
    $record=Join-Path $folder "$stage.json"
    if ($after -lt $last) {
        if ($CheckOnly -or (Test-Path -LiteralPath $record)){throw "Missing $stage data or conflicting receipt"}
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB host RAM'}
        $admission=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage $stage
        Write-Host "Running guarded Turbo CUDA $stage with $Precision projections, $expected tokens and $($admission.free_mib) MiB free"
        $timer=[Diagnostics.Stopwatch]::StartNew()
        $result=& $native --output-format json model sample @options
        $timer.Stop()
        if ($LASTEXITCODE) {throw "CUDA $stage $Precision exited $LASTEXITCODE"}
        $result=$result|ConvertFrom-Json -Depth 64
        if ($result.resumed_after -ne $after) {throw "Unexpected restored step in $stage"}
        [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;Admission=$admission;Receipt=$result;
            ConditioningRun=$ConditioningRun;GridRun=$GridRun}|
            ConvertTo-Json -Depth 64|Set-Content -LiteralPath $record -Encoding utf8NoBOM
    }
    for ($i=1;$i -le $last;$i++) {Confirm-MeshTraceCheckpoint (Join-Path $out ('step-{0:d2}.json' -f $i)) $i}
    if (!(Test-Path -LiteralPath $record -PathType Leaf)) {
        throw "Missing hardware receipt for completed $stage. Preserve the files and use a new run ID to measure this pass."
    }
    $saved=Get-Content -LiteralPath $record -Raw|ConvertFrom-Json -Depth 64
    foreach ($selector in 'ConditioningRun','GridRun') {
        $chosen=if ($selector -eq 'GridRun') {$GridRun} else {$ConditioningRun}
        $recorded=if ($saved.PSObject.Properties[$selector]) {[string]$saved.$selector} else {''}
        if ([string]$chosen -cne $recorded) {throw "Expected $selector '$recorded' for this measurement"}
    }
    $report=$saved.Receipt
    if ($Operators -and $stage -eq 'structure') {
        $ops=$report.operators
        if ($ops.observations.Count -ne 90 -or $ops.reference_glb_sha256 -ne $trace.glb_sha256 -or
            $ops.reference_operators_sha256 -ne $trace.parts[8].sha256) {throw 'Missing operator observations'}
        for ($index=0;$index -lt 90;$index++) {
            $row=$ops.observations[$index]
            if ($trace.parts[8].shape[1] -eq 1160) {
                if ($row.activation_equal -isnot [bool]) {throw 'Missing activation digest comparison'}
                if ($row.PSObject.Properties['reference_attention_backend'] -and
                    ($row.comparison.name -notin 'self-heads','cross-heads' -or
                     $row.reference_attention_backend -notin 'math','flash','efficient','cudnn' -or
                     $row.attention_inputs_equal.Count -ne 3 -or
                     @($row.attention_inputs_equal | Where-Object {$_ -isnot [bool]}).Count)) {
                    throw 'Invalid attention operand comparison'
                }
            }
            if ($Evaluation -eq 'full-attention' -and $row.comparison.name -in 'self-heads','cross-heads' -and
                $row.attention_backend -notin 'flash','efficient','cudnn') {throw 'Unexpected attention backend'}
            if ($Evaluation -in 'warp','warp-mlp','warp-euler','warp-euler-fma' -and $row.comparison.name -in 'self-heads','cross-heads' -and
                $row.attention_backend -ne 'warp-21') {throw 'Unexpected experimental kernel'}
            $number=if($index -lt 57){1}else{2+[Math]::Floor(($index-57)/3)}
            if ($row.step -ne $number -or $row.reference_batch -notin 1,2 -or
                $row.image_slot -lt 0 -or $row.image_slot -ge $row.reference_batch -or
                $row.reference_dtype -notin 'f32','bf16','f16' -or $row.native_dtype -ne $Precision -or
                $row.comparison.values -ne 1024 -or $row.comparison.equal_values -gt 1024 -or
                ![double]::IsFinite($row.comparison.rmse)) {throw "Invalid observation $index"}
        }
        if ($ops.observations[0].comparison.name -ne 'condition' -or
            $ops.observations[56].comparison.name -ne 'velocity' -or
            $ops.observations[-1].comparison.name -ne 'velocity') { throw 'Incorrect observation order' }
        $measurement=$ops.observations[11]
        if ($AttentionStudy) {
            if ($measurement.comparison.name -ne 'self-heads' -or $measurement.reference_attention_backend -ne 'flash' -or
                $measurement.attention_trials.Count -ne 6 -or $measurement.attention_inputs_equal -contains $false) {
                throw 'The study requires exact attention operands and six trials'
            }
            for ($trial=0;$trial -lt 6;$trial++) {
                $entry=$measurement.attention_trials[$trial]
                if ($entry.tile -ne (32 -shl [int][math]::Floor($trial/2)) -or $entry.reverse -ne [bool]($trial%2) -or
                    $entry.comparison.values -ne 1024 -or $entry.comparison.equal_values -gt 1024 -or
                    ![double]::IsFinite($entry.comparison.rmse) -or $entry.activation_equal -isnot [bool]) {
                    throw "Unexpected attention trial $trial"
                }
            }
        } elseif ($measurement.PSObject.Properties['attention_trials']) {throw 'Use -AttentionStudy to verify these results'}
        if ($WarpStudy) {
            if ($measurement.comparison.name -ne 'self-heads' -or $measurement.reference_attention_backend -ne 'flash' -or
                ($measurement.warp_trials.Count -ne 64 -and !($CheckOnly -and $measurement.warp_trials.Count -eq 16)) -or $measurement.attention_inputs_equal -contains $false) {
                throw 'The warp study requires identical attention operands and all variants'
            }
            for ($trial=0;$trial -lt $measurement.warp_trials.Count;$trial++) {
                $entry=$measurement.warp_trials[$trial]
                if ($entry.mode -ne $trial -or $entry.comparison.values -ne 1024 -or $entry.comparison.equal_values -gt 1024 -or
                    ![double]::IsFinite($entry.comparison.rmse) -or $entry.activation_equal -isnot [bool]) {
                    throw "Unexpected warp trial $trial"
                }
            }
        } elseif ($measurement.PSObject.Properties['warp_trials']) {throw 'Use -WarpStudy to verify these results'}
        Write-Host 'Verified 90 synthetic structure observations. Exclude this run from benchmarks.'
    }
    $device=$report.gpu_stage
    & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device -Admission $saved.Admission -RequireLimit
    $reading=& $mesh --output-format json model compare-trace --reference $reference --checkpoint (Join-Path $out $descriptor)
    if ($LASTEXITCODE){throw "Could not isolate $stage"}
    $comparison=$reading|ConvertFrom-Json -Depth 64
    if (!$report.complete -or !$saved.Admission.eligible -or $device.stage -ne $stage -or
        ($comparison.checkpoint|ConvertTo-Json -Depth 32 -Compress) -cne ($report.checkpoint|ConvertTo-Json -Depth 32 -Compress) -or
        ($report.schedule|ConvertTo-Json -Depth 32 -Compress) -cne ($plan|ConvertTo-Json -Depth 32 -Compress)) {
        throw 'Mismatched schedule, checkpoint, or device receipt'
    }
    $stats=Join-Path $folder "$stage.metrics.json"
    if (Test-Path -LiteralPath $stats) {
        if ((Get-Content $stats -Raw).TrimEnd() -cne ($reading -join [Environment]::NewLine).TrimEnd()){throw "Changed metrics for $stage"}
    } elseif (!$CheckOnly) {
        $reading|Set-Content -LiteralPath $stats -Encoding utf8NoBOM
    } else {throw "No saved comparison for $stage"}
    [pscustomobject]@{
        Stage=$stage;Precision=$Precision;Steps=$last;Seconds=$saved.Seconds;PeakReservedMiB=$device.peak_reserved_bytes/1MB
        Values=$comparison.values.values;Rms=$comparison.values.rmse;Max=$comparison.values.peak_absolute_error
        Cosine=$comparison.values.cosine_similarity
    }
}
