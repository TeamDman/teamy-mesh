#Requires -Version 7.4
# SPDX-License-Identifier: MPL-2.0
# Compare the pinned caddy at each measured simplification limit and after
# cleanup. Only numeric data from the offline reference enters this process.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][ValidatePattern('^oracle-geometry-[a-f0-9]{32}$')][string]$DecodeTrace,
    [Parameter(Mandatory)][ValidatePattern('^oracle-geometry-[a-f0-9]{32}$')][string]$ReductionTrace,
    [Parameter(Mandatory)][ValidatePattern('^oracle-geometry-[a-f0-9]{32}$')][string]$RepairTrace
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Get-ReductionFile([string]$Path,[int]$Limit) {
    $file=Get-Item -LiteralPath $Path -Force
    if($file.PSIsContainer -or $file.Length -gt $Limit){throw 'Unexpected reduction fixture'}
    for($item=$file.Directory;$item;$item=$item.Parent){
        if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Linked reduction directory'}
    }
    if($file.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Linked reduction file'}
    $file
}
function Read-ReferenceLog([string]$Folder,[string]$Part){
    $file=Get-ReductionFile (Join-Path $Folder 'progress.jsonl') 32KB
    $events=@(Get-Content -LiteralPath $file.FullName | ForEach-Object {$_|ConvertFrom-Json -Depth 12})
    $end=$events[-1]
    if ($end.stage -cne 'complete' -or $end.part -cne $Part -or $end.policy -cne 'auto'){
        throw "Expected the completed default $Part probe"
    }
    $events
}
function Assert-ReductionArray([string]$Folder,[string]$Name,[int]$Rows,[string]$Expected){
    $meta=Get-ReductionFile (Join-Path $Folder "$Name.json") 512
    $info=Get-Content -LiteralPath $meta.FullName -Raw|ConvertFrom-Json -Depth 4
    $dtype=if($Name.EndsWith('faces')){'torch.int32'}else{'torch.float32'}
    if($info.shape.Count -ne 2 -or $info.shape[0] -ne $Rows -or $info.shape[1] -ne 3 -or
       $info.dtype -cne $dtype -or $info.sha256 -cne $Expected){throw "Unexpected $Name descriptor"}
    $file=Get-ReductionFile (Join-Path $Folder "$Name.bin") ($Rows*12)
    if ($file.Length -ne $Rows*12 -or (Get-FileHash -LiteralPath $file.FullName).Hash -ine $Expected){
        throw "Changed $Name tensor"
    }
}
function Assert-ReductionHeadroom {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $scratch,$native
    $memory=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
    if([Math]::Min($memory.FreePhysicalMemory,$memory.FreeVirtualMemory) -lt 22MB){throw 'Need 22 GiB free RAM and Windows commit'}
}
$exe=Get-ReductionFile $Executable 512MB
if($exe.Name -cne 'teamy-mesh.exe'){throw 'Select the desktop executable'}
$native=(Get-ReductionFile (Join-Path $exe.DirectoryName 'teamy-mesh-native.exe') 512MB).FullName
$scratch=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')
$inputDir=Join-Path $scratch $DecodeTrace
$repair=Join-Path $scratch $RepairTrace
$null=Read-ReferenceLog $inputDir 'decode'
$null=Read-ReferenceLog $repair 'repair'
$records=@(Read-ReferenceLog (Join-Path $scratch $ReductionTrace) 'reduction'|Where-Object stage -CEQ 'reduction')
if (($records.round -join ',') -cne '0,1,2,4,8,16,32,64,512'){throw 'Expected the complete reduction probe without -CaptureRound'}
$original=$env:TEAMY_MESH_HOME
$reserve=$env:TEAMY_MESH_TEST_RESERVE_GIB
try {
    $env:TEAMY_MESH_TEST_RESERVE_GIB=[string][Math]::Max(10,[int]$reserve)
    Assert-ReductionHeadroom
    Assert-ReductionArray $inputDir 'detail_vertices' 12027032 'e59b941e27cf4044c120a59d4aeb70e90b7bc201f86b1aec23a4371ad8027be4'
    Assert-ReductionArray $inputDir 'detail_faces' 24054060 'e5a6e10375aa449d66625ca496e27ee8245840ce60c2071854793483be86cc6e'
    $root=Join-Path $scratch "reduction-check-$([guid]::NewGuid().ToString('N'))"
    $null=New-Item -ItemType Directory -Path $root
    "Isolated test output $root"
    $env:TEAMY_MESH_HOME=Join-Path $root 'profile'
    $out=Join-Path $root 'mesh'
    Assert-ReductionHeadroom
    $log=Join-Path $root 'native.log'
    $data=& $native --output-format json model kandinsky-finish --surface $inputDir --triangles 600000 --output $out --trace 2>$log
    if($LASTEXITCODE){
        Get-Content -LiteralPath $log -Tail 15
        throw "Native reduction failed with $LASTEXITCODE"
    }
    $data|Set-Content -LiteralPath (Join-Path $root 'native.json') -Encoding utf8NoBOM
    $run=$data|ConvertFrom-Json -Depth 24
    if($run.trace.Count -ne $records.Count -or $run.rounds -le 64 -or $run.rounds -gt 512){throw 'Unexpected native reduction length'}
    for ($i=0;$i -lt $records.Count;++$i){
        $expected=$records[$i]
        $actual=$run.trace[$i]
        # The last reference snapshot uses a maximum of 512 rounds. Mesh
        # stops counting as soon as the requested face budget is reached.
        $round=if($expected.round -eq 512){$run.rounds}else{$expected.round}
        if($actual.round -ne $round){throw "Missing native round $round"}
        foreach($key in 'vertices','faces','vertices_sha256','faces_sha256'){
            if ($actual.$key -cne $expected.$key){throw "Mismatch in $key at round $round"}
        }
        "Matched round $round with $($actual.vertices) vertices and $($actual.faces) faces"
    }
    foreach($dir in $out,$repair){
        Assert-ReductionArray $dir 'vertices' 300002 '8f05805723743b8468f0b18dc1b106d9a0f448e13c20759ffd7686540281942f'
        Assert-ReductionArray $dir 'faces' 600000 '74d88f6416b85b9d489fdb3d4d46c580cd118c5f419f19c671316df16e9d9451'
    }
    'Matched all nine pre-cleanup snapshots and both final indexed arrays.'
} finally {
    $env:TEAMY_MESH_HOME=$original
    $env:TEAMY_MESH_TEST_RESERVE_GIB=$reserve
}
