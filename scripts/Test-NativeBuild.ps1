#Requires -Version 7.4
# Run via check-all.ps1 -NativeCpu in a dedicated child shell.
[CmdletBinding()]
param(
    [ValidateRange(1,64)] [int]$Jobs = 1,
    [switch]$GuardActivity,
    [switch]$AllFeatures
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Push-Location -LiteralPath (Split-Path $PSScriptRoot)
try {
    . .\scripts\Use-MeshTorch.ps1
    $common = @('--locked', '--offline', '--jobs', "$Jobs")
    $native = @('--no-default-features', '--features', 'native-encoder')
    if ($AllFeatures) {
        if ($GuardActivity) { & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1') }
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        cargo clippy @common --all-features --all-targets --no-deps -- -D warnings
        if ($LASTEXITCODE) {throw 'All-feature lints failed'}
    }
    if ($GuardActivity) { & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1') }
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    cargo clippy @common @native --lib --bin teamy-mesh-native --tests --no-deps -- -D warnings
    if ($LASTEXITCODE) {throw 'Worker lints failed'}
    if ($GuardActivity) { & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1') }
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    cargo test @common @native --lib -- --test-threads=1
    if ($LASTEXITCODE) {throw 'Worker unit tests failed'}
    if ($GuardActivity) { & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1') }
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    cargo build @common @native --bin teamy-mesh-native
    if ($LASTEXITCODE) {throw 'Worker build failed'}
} finally {
    Pop-Location
}
