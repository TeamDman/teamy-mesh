#Requires -Version 7.4
# Validate saved measurements without contacting the device.
[CmdletBinding()]
param(
    [Parameter(Mandatory)]$Device
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$b=$Device.board
if ($Device.peak_reserved_bytes -le 0 -or $Device.peak_reserved_bytes -gt (12282*1MB) -or
    $Device.reserved_before_bytes -ne 0 -or $Device.allocated_before_bytes -ne 0 -or
    $Device.peak_reserved_bytes -ne $Device.incremental_reserved_bytes -or
    $Device.peak_allocated_bytes -le 0 -or $Device.peak_allocated_bytes -gt $Device.peak_reserved_bytes -or
    $b.samples -lt 6 -or $b.total_mib -ne 24564 -or
    $b.first_free_mib -gt $b.total_mib -or $b.last_free_mib -gt $b.total_mib -or
    $b.minimum_free_mib -gt $b.first_free_mib -or $b.minimum_free_mib -gt $b.last_free_mib -or
    $b.minimum_uncommitted_mib -lt 2048 -or $b.minimum_uncommitted_mib -gt $b.minimum_free_mib -or
    $b.maximum_pending_mib -lt ($b.minimum_free_mib-$b.minimum_uncommitted_mib) -or
    $b.maximum_pending_mib -gt ($b.total_mib-$b.minimum_uncommitted_mib)) {
    throw "Invalid native GPU measurement for $($Device.stage)"
}
Write-Host ("{0} · {1} board samples · first {2}, low {3}, last {4}, least uncommitted {5} MiB" -f
    $Device.stage,$b.samples,$b.first_free_mib,$b.minimum_free_mib,$b.last_free_mib,$b.minimum_uncommitted_mib)
