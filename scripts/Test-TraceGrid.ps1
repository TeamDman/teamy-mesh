#Requires -Version 7.4
# Isolate the dense decoder with the reference latent or one measured
# structure sampler. Use a dedicated PowerShell session for the device setup.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$FlowRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [Parameter(Mandatory)][ValidateSet('f32','bf16')][string]$Precision,
    [switch]$Cuda,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$Precision=$Precision.ToLowerInvariant()
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -CheckOnly -Run $TraceRun -Executable $mesh
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$reference=(Resolve-Path -LiteralPath (Join-Path $scratch "caddy-trace-$TraceRun/capture")).Path
$folder=Join-Path $scratch "trace-grid-$Run"
$source='reference'
$latent=Join-Path $reference 'structure.f32'
if ($FlowRun) {
    $descriptor=Join-Path $scratch "trace-flow-$FlowRun/structure/step-12.json"
    $flow=& $mesh --output-format json model compare-trace --reference $reference --checkpoint $descriptor|ConvertFrom-Json -Depth 48
    if ($LASTEXITCODE -or $flow.checkpoint.stage -ne 'structure') {throw 'Expected matching shape inputs'}
    $source="$FlowRun/$($flow.checkpoint.precision)"
    $latent=[IO.Path]::ChangeExtension($descriptor,'f32')
}
$bytes=[IO.File]::ReadAllBytes($latent)
if ($bytes.Length -ne 524288) {throw 'Expected 32 channels'}
$hash=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([byte[]]$bytes[0..131071]))
$weights=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json')|ConvertFrom-Json
if (!$CheckOnly) {
    if (Test-Path -LiteralPath $folder) {throw 'Use a fresh ID'}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB host RAM'}
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    $onGpu=[bool]$Cuda
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda:$onGpu
    $admission=$null
    $options=@('--latent',$latent,'--resolution','32','--precision',$Precision,'--output',$folder)
    if ($onGpu) {
        $admission=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage decode-structure
        $options+='--cuda'
    }
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $result=& $native --output-format json model structure @options
    $timer.Stop()
    if ($LASTEXITCODE) {throw 'Structure decode failed'}
    [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;Source=$source;Admission=$admission;Report=($result|ConvertFrom-Json -Depth 64)}|
        ConvertTo-Json -Depth 64|Set-Content -LiteralPath "$folder/report.json" -Encoding utf8NoBOM
}
$record=Get-Content -LiteralPath "$folder/report.json" -Raw |ConvertFrom-Json -Depth 64
$m=$record.Report
if ($m.precision -cne $Precision -or $m.side -ne 32 -or $m.latent_sha256 -ne $hash -or $record.Source -cne $source -or
    $m.weights.verified_sha256 -ne $weights.shape.sha256 -or
    (Get-FileHash -LiteralPath "$folder/occupancy-32.u8").Hash -ne $m.occupancy_sha256 -or
    (Get-FileHash -LiteralPath "$folder/logits-64.f32").Hash -ne $m.logits_sha256) {throw 'Invalid structure receipt'}
if ($Cuda) {
    & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $m.gpu_stage -Admission $record.Admission -RequireLimit
} elseif ($record.Admission -or $m.gpu_stage) {
    throw 'Unexpected device in CPU report'
}
$stats=& $mesh --output-format json model compare-trace --reference $reference --occupancy "$folder/occupancy-32.u8"|ConvertFrom-Json
if ($LASTEXITCODE -or $stats.native_cells -ne $m.occupied) {throw 'Invalid mask comparison'}
[pscustomobject]@{
    Source=$source;Precision=$Precision;Cuda=[bool]$Cuda;Seconds=$record.Seconds
    Reference=$stats.reference_cells;Native=$stats.native_cells;Shared=$stats.shared_cells
    Different=($stats.union_cells-$stats.shared_cells);IoU=$stats.iou
}
