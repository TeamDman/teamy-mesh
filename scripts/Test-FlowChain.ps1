#Requires -Version 7.4
# Protocol unit test only. Deliberately synthetic bytes, no model or Podman.
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
$reader=Join-Path $PSScriptRoot 'Read-MeshFlowChain.ps1'
$folder=(New-Item -ItemType Directory -Path (Join-Path (Split-Path $PSScriptRoot) ".scratch/frame-test-$([guid]::NewGuid().ToString('N'))")).FullName
$file=Join-Path $folder ('.' + [guid]::NewGuid().ToString('N') + '.partial')
$stage=@{Stage='structure';Folder=$folder}
$case=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
$weights=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw|ConvertFrom-Json
$noise='1'*64
$bytes=[byte[]]::new(128*4096)
$digest=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
$header=[ordered]@{
    version_format=1;device='cpu';dtype='torch.float32';version='format-test-only'
    stage='structure';completed=1;total=12;sigmas=@(1,0.95);guidance=7.5;seed=42
    latent=$digest;previous=$noise;noise=$noise;weights=$weights.turbo.sha256
    conditioning=$case.conditioning512;occupancy=$null;shape=$null;seconds=0
}
function Write-MeshHeader([IO.BinaryWriter]$Writer) {
    $raw=[Text.Encoding]::UTF8.GetBytes(($header|ConvertTo-Json -Compress))
    $Writer.Write([uint32]$raw.Length)
    $Writer.Write([byte[]]$raw)
}
function Assert-MeshRejected([scriptblock]$Read, [string]$Message) {
    try { $null=& $Read } catch {
        if ($_.Exception.Message -notlike "*$Message*") {throw}
        return
    }
    throw "Accepted invalid stream. Expected $Message"
}
$null=& $reader @stage
Write-Host "Testing synthetic receipt framing with zero tensors in $folder"
$writer=[IO.BinaryWriter]::new([IO.FileStream]::new($file,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read,1))
try {
    Write-MeshHeader $writer
    $writer.Write($bytes,0,12)
    $writer.Flush()
    $state=& $reader @stage -Staging $file
    if ($state.Count -ne 0 -or $state.Offset -ne 0) {throw 'Partial sample was committed'}
    Assert-MeshRejected { & $reader @stage -Staging $file -Finished } 'trailing reference data'
    $writer.Write($bytes,12,$bytes.Length-12)
    $writer.Flush()
    $state=& $reader @stage -Staging $file
    if ($state.Count -ne 1 -or $state.Latest.latent -ne $digest) { throw 'Missing step 1' }
    $header.completed=2
    $header.sigmas=@(0.95,0.90)
    Write-MeshHeader $writer
    $writer.Write($bytes)
    $writer.Flush()
    Assert-MeshRejected {& $reader @stage -Staging $file -Offset $state.Offset} 'does not follow'
} finally { $writer.Dispose() }
$state=& $reader @stage
if ($state.Count -ne 1) {throw 'Invalid step changed the checkpoint chain'}
$next=Join-Path $folder ('.' + [guid]::NewGuid().ToString('N') + '.partial')
$writer=[IO.BinaryWriter]::new([IO.File]::Open($next,[IO.FileMode]::CreateNew))
try {
    $header.previous=$digest
    Write-MeshHeader $writer
    $writer.Write($bytes)
} finally { $writer.Dispose() }
$state=& $reader @stage -Staging $next -Finished
if ($state.Count -ne 2 -or $state.Latest.completed -ne 2) {throw 'Restart did not extend the sequence'}
$header.completed=3
$header.sigmas=@(0.90,0.80)
$last=Join-Path $folder ('.' + [guid]::NewGuid().ToString('N') + '.partial')
$writer=[IO.BinaryWriter]::new([IO.File]::Open($last,[IO.FileMode]::CreateNew))
try {
    Write-MeshHeader $writer
    $bytes[0]=255
    $writer.Write($bytes)
} finally { $writer.Dispose() }
Assert-MeshRejected {& $reader @stage -Staging $last -Finished} 'mismatched inputs'
$state=& $reader @stage
if ($state.Count -ne 2) {throw 'Corruption disrupted an earlier committed step'}
Write-Host 'Synthetic receipt format, truncation, linkage, restart and corruption tests passed'
