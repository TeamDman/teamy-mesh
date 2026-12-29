#Requires -Version 7.4
# Inspect a cold pass without creating a context or holding a GPU reservation.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)]
    [ValidateSet('pipeline','dino','structure','shape512','shape1024','texture','decode-structure','decode-cascade','decode-surface','decode-texture')]
    [string]$Stage
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$stageName=$Stage.ToLowerInvariant()
$a=& $Executable --output-format json model admission --native-stage $stageName|ConvertFrom-Json
if ($LASTEXITCODE -or !$a) {throw "Could not inspect CUDA capacity for $stageName"}
$measured=$a.torch_peak_reserved_mib
$cap=$a.allocator_ceiling_mib
$budget=$a.allocator_budget_mib
$limit=@{pipeline=5120;dino=2304;structure=4096;shape512=4096;shape1024=5120;texture=5120
    'decode-structure'=1024;'decode-cascade'=2304;'decode-surface'=4352;'decode-texture'=4352}
$rounded=[math]::Ceiling(($measured+[math]::Ceiling($measured/4)+256)/256)*256
if ($a.variant -ne 'turbo' -or $a.exporter -ne 'rust' -or $a.native_stage -cne $stageName -or
    $measured -le 0 -or $budget -ne $rounded -or $cap -ne $limit[$stageName] -or $cap -gt $budget -or $measured -gt $cap -or $a.resident_credit_mib -ne 0 -or
    $a.total_mib -ne 24564 -or $a.safety_mib -lt 2048 -or $a.setup_allowance_mib -lt 1662 -or
    $a.non_torch_allowance_mib -lt 32 -or $a.pending_mib -lt 0 -or
    $a.required_free_mib -ne ($budget+$a.setup_allowance_mib+$a.non_torch_allowance_mib+$a.safety_mib+$a.pending_mib)) {
    throw "Invalid admission receipt for $stageName"
}
if (!$a.eligible -or $a.free_mib -lt $a.required_free_mib) {throw "Deferred $stageName. $($a.reason)"}
$a
