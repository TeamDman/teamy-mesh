#Requires -Version 7.4
# Decode the tested native coarse trajectory on a single CPU thread.
# The reference grids are used only to validate the selected rows and compare the result.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ConditioningRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$GridRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$FlowRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [ValidateSet('warp-euler','warp-spatial','warp-frequency','warp-spatial-fma','warp-euler-fma')][string]$Evaluation='warp-euler',
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$reference=Join-Path $scratch "caddy-trace-$TraceRun/capture"
$folder=Join-Path $scratch "trace-cascade-$Run"
$grid=Join-Path $scratch "trace-grid-$GridRun/occupancy-32.u8"
$base=Join-Path $scratch "trace-flow-$FlowRun/shape512/step-04"
$null=& (Join-Path $PSScriptRoot 'Test-TraceFlow.ps1') -TraceRun $TraceRun -Run $FlowRun -Precision bf16 -Stages shape512 -Evaluation $Evaluation -ConditioningRun $ConditioningRun -GridRun $GridRun -CheckOnly
$step=Get-Content -LiteralPath "$base.json" -Raw|ConvertFrom-Json
$weights=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw | ConvertFrom-Json
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
if (!$CheckOnly) {
    if (Test-Path -LiteralPath $folder) {throw 'Choose a fresh ID for the CPU pass'}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB host RAM'}
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1')
    if ($env:CUDA_VISIBLE_DEVICES -cne '-1') {throw 'Use a private GPU-disabled shell'}
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $raw=& $native --output-format json model decode --target cascade --occupancy $grid --latent "$base.f32" --precision f32 --output $folder
    $timer.Stop()
    if ($LASTEXITCODE) {throw 'CPU cascade failed'}
    [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;FlowRun=$FlowRun;GridRun=$GridRun;Report=($raw|ConvertFrom-Json -Depth 32)}|
        ConvertTo-Json -Depth 40|Set-Content -LiteralPath "$folder/report.json" -Encoding utf8NoBOM
}
$entry=Get-Item -LiteralPath $folder
if ($entry.LinkType -or !$entry.PSIsContainer) {throw 'Expected an ordinary result folder'}
$log=Get-Content -LiteralPath "$folder/report.json" -Raw|ConvertFrom-Json -Depth 40
$report=Get-Content -LiteralPath "$folder/decode.json" -Raw|ConvertFrom-Json -Depth 32
$output=Get-Item -LiteralPath "$folder/occupancy-64.u8"
if ($log.FlowRun -cne $FlowRun -or $log.GridRun -cne $GridRun -or $log.Seconds -le 0 -or
    ($log.Report|ConvertTo-Json -Depth 32 -Compress) -cne ($report|ConvertTo-Json -Depth 32 -Compress) -or
    $report.target -cne 'cascade' -or $report.precision -cne 'f32' -or $report.gpu_stage -or
    $report.weights.verified_sha256 -ne $weights.shape.sha256 -or
    $report.occupancy_sha256 -ne $step.occupancy_sha256 -or $report.latent_sha256 -ne $step.latent_sha256 -or
    $output.LinkType -or $output.Length -ne 262144 -or (Get-FileHash -LiteralPath $output.FullName).Hash -ne $report.files.'occupancy-64.u8') {
    throw 'Invalid CPU cascade receipt'
}
$stats=& $mesh --output-format json model compare-trace --reference $reference --occupancy $output.FullName|ConvertFrom-Json
if ($LASTEXITCODE -or $stats.native_cells -ne $report.output_cells) {throw 'Invalid mask comparison'}
[pscustomobject]@{
    Flow=$FlowRun;Seconds=$log.Seconds;Reference=$stats.reference_cells;Native=$stats.native_cells;Shared=$stats.shared_cells
    Different=($stats.union_cells-$stats.shared_cells);IoU=$stats.iou
}
