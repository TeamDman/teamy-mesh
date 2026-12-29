#Requires -Version 7.4
# Compare each entire DINOv3 output with the isolated synthetic reference.
# Each call is a single admitted CUDA stage with both resolutions.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [ValidateSet('standard','phase','frequency','pixels','inputs','channels-last')][string]$Evaluation='standard',
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$Evaluation=$Evaluation.ToLowerInvariant()
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -CheckOnly -Run $TraceRun -Executable $mesh
$reference=(Resolve-Path -LiteralPath (Join-Path $scratch "caddy-trace-$TraceRun/capture")).Path
$trace=Get-Content -LiteralPath "$reference/trace.json" -Raw|ConvertFrom-Json -Depth 64
$fixture=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
$weights=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw|ConvertFrom-Json
$root=Join-Path $scratch "trace-condition-$Run"
$record=Join-Path $root 'measurement.json'
if (!$CheckOnly) {
    $source=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/caddy-input/input.png')).Path
    if ((Get-FileHash -LiteralPath $source).Hash -ne $fixture.source) {throw 'Use the original synthetic PNG'}
    if (Test-Path -LiteralPath $root) {throw 'Use a new ID'}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB of free host RAM'}
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda
    $admission=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage dino
    $opts=@('--image',$source,'--storage','f16','--attention','sdpa','--compare',$reference,'--output',$root,'--cuda')
    if ($Evaluation -ne 'standard') { $opts+=@('--evaluation',$Evaluation) }
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $result=& $native --output-format json model encode @opts
    $timer.Stop()
    if ($LASTEXITCODE) {throw "CUDA DINOv3 returned $LASTEXITCODE"}
    [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;Admission=$admission;Report=($result|ConvertFrom-Json -Depth 64)}|
        ConvertTo-Json -Depth 64|Set-Content -LiteralPath $record -Encoding utf8NoBOM
}
if ((Get-Item -LiteralPath $root).LinkType -or (Get-Item -LiteralPath $record).LinkType) {throw 'Expected an ordinary local measurement'}
$r=Get-Content -LiteralPath $record -Raw|ConvertFrom-Json -Depth 64
$report=$r.Report
if (!$r.Admission.eligible -or $report.gpu_stage.stage -ne 'Dino' -or
    $report.weights.verified_sha256 -ne $weights.dino.sha256 -or $report.sequences.Count -ne 2) {throw 'Unexpected encoder'}
& (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $report.gpu_stage -Admission $r.Admission -RequireLimit
foreach ($i in 0,1) {
    $side=512 -shl $i
    $part=$trace.parts[$i]
    $sequence=$report.sequences[$i]
    $mode=if($sequence.PSObject.Properties['evaluation']){$sequence.evaluation}else{'standard'}
    $item=Get-Item -LiteralPath "$root/conditioning-$side.f32"
    if ($mode -cne $Evaluation -or $item.LinkType -or $item.Length -ne $part.size -or
        $sequence.storage -cne 'f16' -or $sequence.attention -cne 'sdpa' -or
        $sequence.preparation.source_sha256 -ne $fixture.source -or $sequence.preparation.resolution -ne $side -or
        $part.sha256 -ne $sequence.comparison.reference_sha256 -or (Get-FileHash -LiteralPath $item.FullName).Hash -ne $sequence.sha256) {
        throw "Unverified DINOv3 features at $side"
    }
    $read=& $mesh --output-format json model compare-trace --reference $reference --conditioning $item.FullName
    if ($LASTEXITCODE) {throw "Conditioning comparison failed at $side"}
    $diff=$read|ConvertFrom-Json -Depth 32
    if ($diff.reference_glb_sha256 -ne $trace.glb_sha256 -or $diff.reference_sha256 -ne $part.sha256 -or
        $diff.native_sha256 -ne $sequence.sha256 -or $diff.side -ne $side -or $diff.raw_f32.values*4 -ne $part.size -or
        $diff.rounded_bf16.values -ne $diff.raw_f32.values -or
        [Math]::Abs($diff.raw_f32.rmse-$sequence.comparison.root_mean_square_error) -gt 1e-12) {
        throw "Mismatched $side comparison"
    }
    $stats=Join-Path $root "$side.json"
    if ($CheckOnly) {
        if ((Get-Content -LiteralPath $stats -Raw).TrimEnd() -cne ($read -join [Environment]::NewLine).TrimEnd()) {throw "Changed comparison at $side"}
    } else {
        $read|Set-Content -LiteralPath $stats -Encoding utf8NoBOM
    }
    [pscustomobject]@{
        Mode=$mode;Side=$side;Seconds=$r.Seconds;PeakMiB=$report.gpu_stage.peak_reserved_bytes/1MB
        Rms=$diff.raw_f32.rmse;Peak=$diff.raw_f32.peak_absolute_error;Exact=$diff.native_sha256 -eq $diff.reference_sha256
        FloatDifferent=$diff.raw_f32.values-$diff.raw_f32.equal_values
        Bf16Different=$diff.rounded_bf16.values-$diff.rounded_bf16.equal_values
        Bf16Patches=$diff.different_bf16_patches
    }
}
