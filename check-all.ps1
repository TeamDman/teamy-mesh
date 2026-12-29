#Requires -Version 7.4
[CmdletBinding()]
param(
    [ValidateRange(1,64)] [int]$Jobs = 1,
    [switch]$GuardActivity,
    [switch]$NativeCpu,
    [switch]$AllFeatures,
    [switch]$Headless,
    [switch]$TemporaryOutput,
    [switch]$Archive
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-MeshCheck {
    param([string]$Label, [scriptblock]$Action)
    if ($GuardActivity) { & (Join-Path $PSScriptRoot 'scripts/Assert-MeshTestActivity.ps1') }
    & (Join-Path $PSScriptRoot 'scripts/Assert-MeshTestSpace.ps1')
    Write-Host -ForegroundColor Yellow "Checking $Label"
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}

# Build the normal user-facing executable first. Do not link the application
# to LibTorch when linting the optional, separately linked worker.
Push-Location -LiteralPath $PSScriptRoot
try {
    $common = @('--locked', '--offline', '--jobs', "$Jobs")
    Invoke-MeshCheck 'formatting' {
        rustup run nightly -- cargo fmt --all -- --check
    }
    Invoke-MeshCheck 'desktop and CLI lints' {
        cargo clippy @common --all-targets --no-deps -- -D warnings
    }
    Invoke-MeshCheck 'SDK without the desktop' {
        cargo clippy @common --no-default-features --lib --example local_job --no-deps -- -D warnings
    }
    Invoke-MeshCheck 'desktop and archive comparison tool' {
        cargo build @common --bin teamy-mesh --example qualify_views
    }
    Invoke-MeshCheck 'tests' {
        cargo test @common -- --test-threads=1
    }
    if ($Headless -or $Archive) { $exe = & .\scripts\Get-MeshDebugBinary.ps1 -CargoOnly }
    if ($Headless) {
        if ($GuardActivity) { & .\scripts\Assert-MeshTestActivity.ps1 }
        & .\scripts\Test-Windows.ps1 -Executable $exe -TemporaryOutput:$TemporaryOutput
        if ($GuardActivity) { & .\scripts\Assert-MeshTestActivity.ps1 }
        & .\scripts\Test-Cutout.ps1 -Executable $exe -TemporaryOutput:$TemporaryOutput
    }
    if ($Archive) {
        if ($GuardActivity) { & .\scripts\Assert-MeshTestActivity.ps1 }
        & .\scripts\Test-Reference.ps1 -Exe $exe
    }
    if ($NativeCpu -or $AllFeatures) {
        # Limit the LibTorch environment to this child. Inference is separate.
        Invoke-MeshCheck 'native CPU build and unit tests' {
            $nativeArgs = @('-Jobs', "$Jobs")
            if ($GuardActivity) { $nativeArgs += '-GuardActivity' }
            if ($AllFeatures) { $nativeArgs += '-AllFeatures' }
            & pwsh -NoLogo -NoProfile -NonInteractive -File .\scripts\Test-NativeBuild.ps1 @nativeArgs
        }
    }
} finally {
    Pop-Location
}
