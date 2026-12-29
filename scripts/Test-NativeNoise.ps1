#Requires -Version 7.4
# CPU only. Compare the actual initial draws, before loading any weights.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
. (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1')
if ($env:CUDA_VISIBLE_DEVICES -ne '-1'){throw 'Requires CUDA hidden'}
$native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$reference=Join-Path $scratch "caddy-trace-$TraceRun/capture"
$folder=Join-Path $scratch "draw-$Run"
if (!$CheckOnly){
    if (Test-Path -LiteralPath $folder){throw 'Use a fresh comparison label'}
    $null=New-Item -ItemType Directory -Path $folder
} elseif ((Get-Item -LiteralPath $folder).LinkType) {throw 'Expected an ordinary comparison directory'}
foreach ($stage in 'shape1024','texture'){
    foreach ($mode in 'standard','fused'){
        $opts=@('--output-format','json','model','compare-trace','--reference',$reference,'--noise',$stage)
        $label='initial-noise'
        if ($mode -eq 'fused'){$opts+='--fused';$label+='-fma'}
        $path=Join-Path $folder "$stage-$mode.json"
        $raw=& $native @opts
        if ($LASTEXITCODE) {throw "Failed to reconstruct $stage $mode"}
        $metrics=$raw|ConvertFrom-Json -Depth 12
        if ($metrics.name -cne $label -or $metrics.values -ne 431008 -or $metrics.equal_values -lt 0 -or
            $metrics.equal_values -gt $metrics.values -or $metrics.reference_rms -le 0 -or
            ![double]::IsFinite($metrics.peak_absolute_error) -or $metrics.peak_absolute_error -lt 0) {
            throw "Invalid comparison for $stage $mode"
        }
        if ($CheckOnly){
            if ((Get-Content -LiteralPath $path -Raw).TrimEnd() -cne ($raw -join [Environment]::NewLine).TrimEnd()){
                throw "Stored comparison differs for $stage $mode"
            }
        }else{
            $raw|Set-Content -LiteralPath $path -Encoding utf8NoBOM
        }
        [pscustomobject]@{Stage=$stage;Mode=$mode;Values=$metrics.values;Equal=$metrics.equal_values;RMSE=$metrics.rmse;Peak=$metrics.peak_absolute_error}
        if ($mode -eq 'fused' -and ($metrics.equal_values -ne 431008 -or $metrics.rmse -ne 0 -or $metrics.peak_absolute_error -ne 0)) {
            throw "Fused draw differs at $stage"
        }
    }
}
