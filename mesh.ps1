#Requires -Version 7.4
# Run an already-built checkout. No build, install, download or service changes.
# The optional private hint points at the existing Cargo cache for this checkout.
$ErrorActionPreference='Stop'
$mesh=& (Join-Path $PSScriptRoot 'scripts/Get-MeshDebugBinary.ps1')
if ($args.Count -eq 0) { & $mesh gui } else { & $mesh @args }
exit $LASTEXITCODE
