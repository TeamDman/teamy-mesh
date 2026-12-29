#Requires -Version 7.4
# Select a private base directory for the synthetic tests. Never create,
# claim or clear a Cargo target from an inference or replay script.
[CmdletBinding()]
param([switch]$TemporaryOutput)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$TemporaryOutput) {
    $scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
    if (Test-Path -LiteralPath $scratch) {
        $folder=Get-Item -LiteralPath $scratch -Force
        if (!$folder.PSIsContainer -or ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Expected the ordinary repository scratch folder'
        }
    }
    return $scratch
}
if (!$env:CARGO_TARGET_DIR -or ![IO.Path]::IsPathFullyQualified($env:CARGO_TARGET_DIR)) {
    throw 'Select the verified checkout target before using -TemporaryOutput'
}
$target=Get-Item -LiteralPath $env:CARGO_TARGET_DIR -Force
$directory=Get-Item -LiteralPath (Join-Path $target.FullName 'mesh-temp') -Force
$owner=Get-Item -LiteralPath (Join-Path $target.FullName '.workspace-manifest') -Force
$manifest=Get-Item -LiteralPath (Join-Path $PSScriptRoot '../Cargo.toml') -Force
foreach ($item in $owner,$directory,$manifest) {
    while ($item) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'A synthetic run cannot cross a redirected path'
        }
        $item=if ($item -is [IO.DirectoryInfo]) {$item.Parent} else {$item.Directory}
    }
}
if (!$target.PSIsContainer -or !$directory.PSIsContainer -or $owner.PSIsContainer -or $owner.Length -gt 32768 -or
    $directory.FullName -ne $env:TEMP -or $directory.FullName -ne $env:TMP -or
    ($env:CARGO_BUILD_BUILD_DIR -and $target.FullName -ne $env:CARGO_BUILD_BUILD_DIR) -or
    (Get-Content -LiteralPath $owner.FullName -Raw).Trim() -ne $manifest.FullName) {
    throw 'Use the assigned checkout target and its mesh-temp folder'
}
return $directory.FullName
