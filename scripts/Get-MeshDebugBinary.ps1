#Requires -Version 7.4
# Use the same target directory Cargo resolved for this checkout. This command
# builds nothing. The checkout's private cache hint is optional. Use -CargoOnly
# when selecting the exact binary produced by a build in the caller's shell.
# -CheckoutOnly requires the private, checkout-specific Cargo cache. Use it
# when a provider client runs under another workspace's Cargo environment.
[CmdletBinding()]
param(
    [ValidateSet('teamy-mesh','teamy-mesh-native','qualify_views')]
    [string]$Name='teamy-mesh',
    [switch]$CargoOnly,
    [switch]$CheckoutOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if ($CargoOnly -and $CheckoutOnly) {throw 'Choose one of -CargoOnly and -CheckoutOnly'}
Push-Location -LiteralPath (Split-Path $PSScriptRoot)
$hint=Join-Path (Split-Path $PSScriptRoot) '.scratch/cargo-target'
$oldTarget=$env:CARGO_TARGET_DIR
$oldBuild=$env:CARGO_BUILD_BUILD_DIR
try {
    $privateTarget=$CheckoutOnly -or (!$CargoOnly -and !$oldTarget -and !$oldBuild -and (Test-Path -LiteralPath $hint -PathType Leaf))
    if ($privateTarget) {
        if (!(Test-Path -LiteralPath $hint -PathType Leaf)) {throw 'No private target recorded for this checkout'}
        if ((Get-Item -LiteralPath $hint -Force).LinkType) {throw 'Invalid private cache hint'}
        $manifest=cargo locate-project --workspace --message-format plain --manifest-path (Join-Path (Split-Path $PSScriptRoot) 'Cargo.toml')
        if ($LASTEXITCODE) {throw 'Unable to identify the checkout'}
        $manifest=(Resolve-Path -LiteralPath $manifest).Path
        $identity=$manifest.Replace('/','\').ToUpperInvariant()
        $digest=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($identity))).Substring(0,16).ToLowerInvariant()
        $checkoutName=(Split-Path (Split-Path $manifest -Parent) -Leaf) -replace '[^A-Za-z0-9._-]','-'
        $target=(Get-Content -LiteralPath $hint -Raw).Trim()
        if ($target -notmatch '^[A-Za-z]:\\CargoTargets\\[A-Za-z0-9._-]+$' -or (Split-Path $target -Leaf) -ne "$checkoutName--$digest") {
            throw 'The local target hint does not match this checkout'
        }
        $owner=Join-Path $target '.workspace-manifest'
        if ((Get-Item -LiteralPath (Split-Path $target) -Force).LinkType -or
            (Get-Item -LiteralPath $target).LinkType -or (Get-Item -LiteralPath $owner -Force).LinkType -or
            (Get-Content -LiteralPath $owner -Raw).Trim() -ne $manifest) {throw 'Missing or mismatched target owner'}
        $env:CARGO_TARGET_DIR=$target
        $env:CARGO_BUILD_BUILD_DIR=$target
    }
    $metadata = & cargo metadata --format-version 1 --locked --offline --no-deps
    if ($LASTEXITCODE) { throw 'Unable to resolve the Cargo target directory. Supply an executable path explicitly.' }
    $resolved = $metadata | ConvertFrom-Json -Depth 40
    if ($privateTarget -and
        ($resolved.workspace_root -ne (Split-Path $manifest -Parent) -or
         $resolved.target_directory -ne $env:CARGO_TARGET_DIR -or ($resolved.PSObject.Properties['build_directory'] -and
         $resolved.build_directory -ne $env:CARGO_BUILD_BUILD_DIR))) {
        throw 'Resolved target does not match the private cache'
    }
    $target = $resolved.target_directory
    if (![IO.Path]::IsPathFullyQualified($target)) {throw 'Expected an absolute Cargo target directory'}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $target
    $folder = Join-Path $target 'debug'
    if ($Name -eq 'qualify_views') { $folder = Join-Path $folder 'examples' }
    $binary = Join-Path $folder "$Name.exe"
    if (!(Test-Path -LiteralPath $binary -PathType Leaf)) {throw "Build $Name first. Expected $binary"}
    if ($privateTarget) {
        foreach ($path in @((Join-Path $target 'debug'), $folder, $binary)) {
            if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw 'Expected an ordinary checkout-owned executable path'
            }
        }
    }
    $binary
} finally {
    $env:CARGO_TARGET_DIR=$oldTarget
    $env:CARGO_BUILD_BUILD_DIR=$oldBuild
    Pop-Location
}
