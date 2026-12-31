#Requires -Version 7.4
# Run an already-built checkout. No build, install, download or service changes.
# The optional private hint points at the existing Cargo cache for this checkout.
$ErrorActionPreference='Stop'
$mesh=& (Join-Path $PSScriptRoot 'scripts/Get-MeshDebugBinary.ps1')
# Opt into a separate history when the installed program predates this
# checkout's worker formats. Leave all caller-supplied CLI options intact.
$preview=$args.Count -gt 0 -and $args[0] -eq '-Preview'
$previousHome=$env:TEAMY_MESH_HOME
$launch=$args
try {
    if ($preview) {
        $base=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
        if (![IO.Path]::IsPathFullyQualified($base)){throw 'Unable to resolve a preview profile'}
        $env:TEAMY_MESH_HOME=Join-Path $base 'TeamDman/teamy-mesh/studio-preview'
        $launch=@($args|Select-Object -Skip 1)
    }
    if ($launch.Count -eq 0) { & $mesh gui } else { & $mesh @launch }
    $code=$LASTEXITCODE
} finally {
    if ($preview) {$env:TEAMY_MESH_HOME=$previousHome}
}
exit $code
