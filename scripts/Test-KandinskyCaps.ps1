#Requires -Version 7.4
# SPDX-License-Identifier: MPL-2.0
# Compare four tiny open solids from the isolated geometry probe. The only
# external inputs read by Mesh are bounded F32 vertices and I32 indices.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][ValidatePattern('^oracle-geometry-[a-f0-9]{32}$')][string]$Trace
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Get-CapItem([string]$Path,[int]$Limit=-1) {
    $item=Get-Item -LiteralPath $Path -Force
    if ($item.PSIsContainer -ne ($Limit -eq -1) -or ($Limit -gt 0 -and $item.Length -gt $Limit)){throw 'Unexpected cap fixture size'}
    $current=$item
    while($current){
        if ($current.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Unexpected link in test path'}
        $current=if($current -is [IO.DirectoryInfo]){$current.Parent}else{$current.Directory}
    }
    $item.FullName
}
function Invoke-CapCheck([string]$Program) {
    $log=Join-Path $root "$shape-$($args[0]).log"
    $out=& $Program --output-format json @args 2>$log
    if($LASTEXITCODE){
        Get-Content -LiteralPath $log -Tail 15|Write-Host
        throw "Failed Mesh cap replay with $LASTEXITCODE"
    }
    $out|ConvertFrom-Json -Depth 24
}
function Get-OrientedFaces([string]$File) {
    $data=[IO.File]::ReadAllBytes((Get-CapItem $File 96))
    if($data.Length % 12){throw 'Incomplete face array'}
    # Canonicalize cyclic permutations, while preserving winding.
    $keys=for($i=0;$i -lt $data.Length;$i+=12){
        $a=[BitConverter]::ToInt32($data,$i)
        $b=[BitConverter]::ToInt32($data,($i+4))
        $c=[BitConverter]::ToInt32($data,($i+8))
        if($a -lt $b -and $a -lt $c){"$a,$b,$c"}
        elseif($b -lt $c){"$b,$c,$a"}
        else{"$c,$a,$b"}
    }
    ($keys|Sort-Object) -join '|'
}
function Assert-CapResources {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $scratch,$exe
    $memory=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
    if([Math]::Min($memory.FreePhysicalMemory,$memory.FreeVirtualMemory) -lt 21MB){throw 'Need 21 GiB of host RAM and free commit'}
}
$exe=Get-CapItem $Executable 0
if([IO.Path]::GetFileName($exe) -cne 'teamy-mesh.exe'){throw 'Select the desktop executable'}
$native=Get-CapItem (Join-Path (Split-Path $exe) 'teamy-mesh-native.exe') 0
$scratch=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')
$source=Get-CapItem (Join-Path $scratch $Trace)
$events=@(Get-Content -LiteralPath (Get-CapItem (Join-Path $source 'progress.jsonl') 16KB)|ForEach-Object{$_|ConvertFrom-Json})
if ($events[-1].stage -cne 'complete' -or $events[-1].part -cne 'caps' -or $events[-1].policy -cne 'auto'){throw 'Expected the completed synthetic caps probe'}
$oldHome=$env:TEAMY_MESH_HOME
$oldReserve=$env:TEAMY_MESH_TEST_RESERVE_GIB
try{
    $env:TEAMY_MESH_TEST_RESERVE_GIB=[string][Math]::Max(10,[int]$oldReserve)
    Assert-CapResources
    $root=Join-Path $scratch "caps-check-$([guid]::NewGuid().ToString('N'))"
    $null=New-Item -ItemType Directory -Path $root -ErrorAction Stop
    "Isolated test output $root"
    $env:TEAMY_MESH_HOME=Join-Path $root 'profile'
    foreach ($shape in 'square','triangle','reversed','concave'){
        $case=Get-CapItem (Join-Path $source $shape)
        $ref=@($events|Where-Object {$_.stage -ceq 'capped' -and $_.case -ceq $shape})
        if ($ref.Count -ne 1){throw 'Missing reference statistics'}
        $expected=$ref[0]
        foreach ($name in 'detail_vertices','detail_faces','vertices','faces'){
            $info=Get-Content -LiteralPath (Get-CapItem (Join-Path $case "$name.json") 512) -Raw|ConvertFrom-Json
            $hash=(Get-FileHash -LiteralPath (Get-CapItem (Join-Path $case "$name.bin") 96)).Hash
            if ($info.sha256 -ine $hash){throw 'Changed reference tensor'}
        }
        Assert-CapResources
        $folder=Join-Path $root $shape
        $result=Invoke-CapCheck $native model kandinsky-finish --surface $case --output $folder --trace
        $result|ConvertTo-Json -Depth 20|Set-Content -LiteralPath (Join-Path $folder 'finish.json') -Encoding utf8NoBOM
        $audit=Invoke-CapCheck $exe inspect --glb (Join-Path $folder 'geometry.glb') --overlaps
        $audit|ConvertTo-Json -Depth 20|Set-Content -LiteralPath (Join-Path $folder 'audit.json') -Encoding utf8NoBOM
        $volume=$audit.largest_components[0].signed_volume
        $match=(Get-OrientedFaces (Join-Path $folder 'faces.bin')) -ceq (Get-OrientedFaces (Join-Path $case 'faces.bin'))
        $equal=$result.faces.sha256 -ieq (Get-FileHash -LiteralPath (Join-Path $case 'faces.bin')).Hash
        [ordered]@{shape=$shape; input_edges=$result.holes.boundary_edges; projected=$result.holes.projected
            triangles=$audit.triangles; flipped=$result.cleanup.reversed_faces; signed_volume=$volume
            same_oriented_faces=$match; same_face_bytes=$equal; flags=$audit.review} |ConvertTo-Json -Compress
        if (!$match -or !$equal -or $result.holes.boundary_edges -ne $expected.before -or $result.holes.projected -ne 1 -or
            $result.holes.unresolved_edges -ne 0 -or $result.holes.added_triangles -ne ($expected.before - 2) -or
            $audit.triangles -ne $expected.faces -or $audit.components -ne 1 -or $audit.boundary_edges -ne 0 -or
            $audit.winding_conflicts -ne 0 -or $audit.nonmanifold_edges -ne 0 -or $audit.degenerate_triangles -ne 0 -or
            $audit.review.Count -or !$audit.overlaps.geometry.complete -or $audit.overlaps.geometry.overlapping_pairs -or
            $volume -le 0 -or [Math]::Abs($expected.volume - $volume) -gt 1e-7 -or
            $result.vertices.sha256 -ine (Get-FileHash -LiteralPath (Join-Path $case 'vertices.bin')).Hash){
            throw "Cap comparison failed on $shape"
        }
    }
} finally {
    $env:TEAMY_MESH_HOME=$oldHome
    $env:TEAMY_MESH_TEST_RESERVE_GIB=$oldReserve
}
