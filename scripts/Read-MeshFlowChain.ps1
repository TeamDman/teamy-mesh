#Requires -Version 7.4
# Validate a contiguous reference-only chain before every restart. When -Staging
# is supplied, copy only complete, digest-checked frames to atomic receipts.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('structure','shape512','shape1024','texture')][string]$Stage,
    [Parameter(Mandatory)][string]$Folder,
    [string]$Staging,
    [ValidateRange(0,67108864)][long]$Offset=0,
    [switch]$Finished
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$folderItem=Get-Item -LiteralPath $Folder -Force
if (!$folderItem.PSIsContainer -or $folderItem.LinkType) {throw 'Expected a private schedule folder'}
$case=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
$weights=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw|ConvertFrom-Json
$steps=if ($Stage -in 'shape512','shape1024') {4} else {12}
$seed=if ($Stage -eq 'texture') {43} else {42}
$features=if ($Stage -in 'structure','shape512') {$case.conditioning512} else {$case.conditioning1024}
$mask=if ($Stage -eq 'shape512') {$case.grid32.sha256} elseif ($Stage -ne 'structure') {$case.grid64.sha256}
$tokens=if ($Stage -eq 'structure') {4096} elseif ($Stage -eq 'shape512') {$case.grid32.count} else {$case.grid64.count}
$shape=if ($Stage -eq 'texture') {$case.shape}
if ($tokens -lt 1 -or $tokens -gt 32768 -or ($Stage -eq 'texture' -and !$shape)) {throw 'Unpinned caddy schedule'}
$size=128*$tokens

function Read-MeshStep([IO.BinaryReader]$Reader, [int]$Index, $Before, [bool]$Partial) {
    $start=$Reader.BaseStream.Position
    $remaining=$Reader.BaseStream.Length-$start
    if ($Partial -and $remaining -lt 4) {return}
    $length=$Reader.ReadUInt32()
    if ($length -lt 2 -or $length -gt 65536) {throw 'Invalid frame header size'}
    if ($Partial -and $remaining -lt 4+$length+$size) {return}
    if (!$Partial -and $remaining -ne 4+$length+$size) {throw 'Invalid saved frame size'}
    $raw=$Reader.ReadBytes($length)
    $header=[Text.Encoding]::UTF8.GetString($raw) | ConvertFrom-Json -Depth 6
    $payload=$Reader.ReadBytes($size)
    $digest=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($payload))
    $guidance=if ($Stage -eq 'structure' -and $Index -le 9) {7.5} else {1.0}
    if ($header.version_format -ne 1 -or $header.device -ne 'cpu' -or $header.dtype -ne 'torch.float32' -or
        $header.stage -cne $Stage -or $header.seed -ne $seed -or $header.weights -ne $weights.turbo.sha256 -or
        $header.conditioning -ne $features -or $header.occupancy -ne $mask -or $header.shape -ne $shape -or
        $header.completed -ne $Index -or $header.total -ne $steps -or $header.guidance -ne $guidance -or
        !$header.version -or $header.noise -cnotmatch '^[a-f0-9]{64}$' -or $header.sigmas.Count -ne 2 -or
        ![double]::IsFinite($header.sigmas[0]) -or ![double]::IsFinite($header.sigmas[1]) -or
        $header.sigmas[0] -le $header.sigmas[1] -or $header.sigmas[1] -lt 0 -or
        (($Index -eq $steps) -ne ($header.sigmas[1] -eq 0)) -or $payload.Length -ne $size -or
        $header.latent -ne $digest -or ![double]::IsFinite($header.seconds) -or $header.seconds -lt 0) {
        throw "Reference step $Index has mismatched inputs, schedule or output"
    }
    if (!$Before) {
        if ($header.previous -ne $header.noise -or $header.sigmas[0] -ne 1) {throw 'Expected initial noise and sigma'}
    } elseif ($header.previous -ne $Before.latent -or $header.version -ne $Before.version -or
              $header.noise -ne $Before.noise -or $header.sigmas[0] -ne $Before.sigmas[1]) {
        throw "Reference step $Index does not follow its predecessor"
    }
    if ($Partial) {
        $destination=Join-Path $Folder ('step-{0:d2}.bin' -f $Index)
        $temporary=Join-Path $Folder ('.' + [guid]::NewGuid().ToString('N') + '.step')
        $writer=[IO.BinaryWriter]::new([IO.File]::Open($temporary,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None))
        try {
            $writer.Write([uint32]$length)
            $writer.Write([byte[]]$raw)
            $writer.Write([byte[]]$payload)
            $writer.Flush()
            $writer.BaseStream.Flush($true)
        } finally { $writer.Dispose() }
        [IO.File]::Move($temporary,$destination,$false)
        Write-Host ("Retained {0} step {1}/{2} after {3:n1} seconds of reference sampling" -f $Stage,$Index,$steps,$header.seconds)
    }
    $header
}

$previous=$null
$count=0
foreach ($item in Get-ChildItem -LiteralPath $Folder -Filter 'step-*.bin' -Force | Sort-Object Name) {
    $count++
    if ($count -gt $steps -or $item.Name -cne ('step-{0:d2}.bin' -f $count) -or $item.LinkType -or
        $item.PSIsContainer -or $item.Length -gt $size+65540) {throw 'Invalid or missing reference step'}
    $reader=[IO.BinaryReader]::new([IO.File]::OpenRead($item.FullName))
    try { $previous=Read-MeshStep $reader $count $previous $false } finally { $reader.Dispose() }
}
if ($Staging) {
    $file=Get-Item -LiteralPath $Staging -Force
    if ($file.LinkType -or $file.PSIsContainer -or $file.DirectoryName -ne $folderItem.FullName -or
        $file.Name -notmatch '^\.[a-f0-9]{32}\.partial$' -or $file.Length -lt $Offset -or
        $file.Length -gt ($size+65540)*$steps) {throw 'Unexpected stream path or length'}
    $reader=[IO.BinaryReader]::new([IO.File]::Open($file.FullName,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite))
    try {
        $reader.BaseStream.Position=$Offset
        while ($count -lt $steps) {
            $next=Read-MeshStep $reader ($count+1) $previous $true
            if (!$next) {break}
            $previous=$next
            $Offset=$reader.BaseStream.Position
            $count++
        }
        if ($Finished -and $Offset -ne $reader.BaseStream.Length) {throw 'Incomplete or unexpected trailing reference data'}
    } finally { $reader.Dispose() }
}
[pscustomobject]@{Count=$count;Total=$steps;Offset=$Offset;Latest=$previous}
