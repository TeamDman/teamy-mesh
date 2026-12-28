#Requires -Version 7.4
# Optional reserve for local verification. It only applies to test scripts.
# Fail before starting a stage. Never delete data or redirect another process.
[CmdletBinding()]
param([string[]]$Destination=@())
$ErrorActionPreference='Stop'
if (!$env:TEAMY_MESH_TEST_RESERVE_GIB) {return}
$minimum=[int]$env:TEAMY_MESH_TEST_RESERVE_GIB
if ($minimum -le 0) { throw 'Set TEAMY_MESH_TEST_RESERVE_GIB to a positive integer or leave it unset' }
$paths=@($PSScriptRoot, $env:SystemRoot, [IO.Path]::GetTempPath(), $env:CARGO_HOME, $env:CARGO_TARGET_DIR) + $Destination
$roots=$paths | Where-Object { $_ } | ForEach-Object {
    [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($_))
} | Sort-Object -Unique
foreach($root in $roots) {
    $free=[IO.DriveInfo]::new($root).AvailableFreeSpace
    Write-Verbose ("{0} has {1:n2} GiB free" -f $root, ($free/1GB))
    if ($free -lt $minimum * 1GB) {
        throw ("Deferring verification on {0} with {1:n2} GiB available. Requested reserve is {2} GiB." -f $root, ($free/1GB), $minimum)
    }
}
