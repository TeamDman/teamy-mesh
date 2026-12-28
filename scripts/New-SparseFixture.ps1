#Requires -Version 7.4
# A deliberately asymmetric group of neighboring cells, with a missing center and
# three disconnected rows. A cheap regression for decoder and atlas development.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Folder)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $Folder -ErrorAction Stop | Out-Null
$Root = (Resolve-Path -LiteralPath $Folder).Path
foreach ($side in 32,64) {
    $bytes = [byte[]]::new($side * $side * $side)
    $count = 0
    for ($x=0;$x -lt 4;$x++) {
        for ($y=0;$y -lt 4;$y++) {
            for ($z=0;$z -lt 3;$z++) {
                if (($x -eq 1 -and $y -eq 1 -and $z -eq 1) -or ($x -eq 3 -and $y -ge 2)) { continue }
                $center = $side / 2 - 2
                $bytes[(($center+$x)*$side+$center+$y)*$side+$center+$z] = 1
                $count++
            }
        }
    }
    foreach ($p in @(@(2,2,2),@(7,7,7),@(9,9,9))) {
        $bytes[($p[0]*$side+$p[1])*$side+$p[2]] = 1
        $count++
    }
    if ($count -ne 44) {throw 'Bad fixture count'}
    [IO.File]::WriteAllBytes((Join-Path $Root "mask-$side.u8"), $bytes)
}
foreach ($name in 'shape','texture') {
    $stream = [IO.BinaryWriter]::new([IO.File]::Open((Join-Path $Root "$name.f32"),[IO.FileMode]::CreateNew))
    $phase = if ($name -eq 'shape') { 37 } else { 79 }
    try {
        for ($i=0;$i -lt 32*44;$i++) {
            $stream.Write([single](((($i*$phase+23) % 1024)-512) / 512.0))
        }
    } finally { $stream.Dispose() }
}
Get-ChildItem -LiteralPath $Root | Sort-Object Name | Get-FileHash -Algorithm SHA256 | Select-Object Path,Hash
