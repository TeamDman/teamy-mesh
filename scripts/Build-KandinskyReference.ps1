#Requires -Version 7.4
# SPDX-License-Identifier: MPL-2.0
# Explicit per-target rebuilds. No cloning, machine start, service changes or model access.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$Machine,
    [Parameter(Mandatory)][ValidateSet('images','ops','flex')][string]$Target,
    [string]$Source,
    [switch]$FetchPublicPackages,
    [switch]$InspectOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$pod=(Get-Command podman.exe -CommandType Application|Select-Object -First 1).Source
$connection=@('--connection',$Machine)
if((& $pod @connection info --format '{{.Host.Security.Rootless}}') -cne 'true' -or $LASTEXITCODE){
    throw 'Select an already running rootless Podman connection'
}
$repo=Split-Path $PSScriptRoot
$base=Join-Path $repo 'reference/kandinsky'
$prefix='localhost/teamy-mesh-kandinsky-'
function Assert-ReferenceBuildCapacity {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    foreach($drive in 'C','F','G'){
        if ((Get-PSDrive -Name $drive).Free -lt 10GB){throw "Disk reserve for $drive"}
    }
    $ram=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
    if([math]::Min($ram.FreePhysicalMemory,$ram.FreeVirtualMemory) -lt 14MB){throw 'Need 14 GiB free memory and Windows commit'}
}
function Get-ReferenceImage([string]$Tag){
    $id=& $pod @connection image inspect --format '{{.Id}}' "$prefix$Tag"
    if($LASTEXITCODE -or $id -cnotmatch '^(sha256:)?[a-f0-9]{64}$'){throw "Missing or invalid $Tag image"}
    return $id.Replace('sha256:','')
}
function Build-ReferenceImage([string]$Folder,[string]$Tag,[switch]$Download){
    & $pod @connection image exists "$prefix$Tag"
    if(!$LASTEXITCODE){
        "$Tag $(Get-ReferenceImage $Tag)"
        return
    }
    if($LASTEXITCODE -ne 1){throw 'Failed to check local images'}
    if($InspectOnly){throw "Missing local image $Tag"}
    if($Download -and !$FetchPublicPackages){throw "Missing $Tag. Public package fetching was not enabled."}
    Assert-ReferenceBuildCapacity
    $dir=Get-Item -LiteralPath (Join-Path $base $Folder)
    $file=if($Download){'Containerfile.downloads'}else{'Containerfile'}
    foreach($p in $dir.FullName,(Join-Path $dir.FullName $file),(Join-Path $dir.FullName '.containerignore')){
        if((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Redirected build input'}
    }
    foreach($child in Get-ChildItem -LiteralPath $dir.FullName -Recurse -Force){
        if($child.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Redirected build context'}
    }
    $opts=@('build','--pull=never','--http-proxy=false','--jobs=1','--cap-drop=all','--security-opt=no-new-privileges')
    if(!$Download){$opts+='--network=none'}
    $opts+=@('-f',(Join-Path $dir.FullName $file),'-t',"$prefix$Tag",$dir.FullName)
    & $pod @connection @opts
    if($LASTEXITCODE){throw "Build failed for $Tag"}
    "$Tag $(Get-ReferenceImage $Tag)"
}
function Get-ReferenceMount([string]$Local,[string]$Destination,[switch]$Writable){
    $item=Get-Item -LiteralPath $Local -Force
    if(!$item.PSIsContainer -or $item.FullName.Contains(',') -or $item.FullName -notmatch '^([A-Za-z]):\\(.+)$'){throw 'Expected a local ordinary folder'}
    $linux='/mnt/'+$Matches[1].ToLowerInvariant()+'/'+$Matches[2].Replace('\','/')
    while($item){
        if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Redirected source or output'}
        $item=$item.Parent
    }
    $mode=if($Writable){'rw'}else{'ro'}
    "--mount=type=bind,src=$linux,target=$Destination,$mode"
}
if($Target -eq 'images'){
    Build-ReferenceImage '.' 'wheels:2' -Download
    Build-ReferenceImage '.' 'runtime:1'
    Build-ReferenceImage 'toolchain' 'packages:1' -Download
    Build-ReferenceImage 'toolchain' 'compiler:1'
    Build-ReferenceImage 'flex' 'flex-archive:1' -Download
    Build-ReferenceImage 'renderer' 'renderer-archives:1' -Download
    Build-ReferenceImage 'renderer' 'renderer:1'
    return
}
if($FetchPublicPackages){throw 'Extensions always build offline'}
$flags=@('run','--rm','--pull=never','--http-proxy=false','--read-only','--cap-drop=all','--security-opt=no-new-privileges',
    '--user=10001:10001','--network=none','--pids-limit=192','--cpus=2','--memory=8g','--memory-swap=8g','--timeout=3600',
    '--ulimit=core=0','--tmpfs=/tmp:rw,size=2g,nodev,nosuid','--env=HOME=/tmp','--env=CUDA_VISIBLE_DEVICES=-1',
    '--env=MAX_JOBS=1','--env=TORCH_CUDA_ARCH_LIST=8.9','--env=PYTHONDONTWRITEBYTECODE=1','--entrypoint=python')
if ($Target -eq 'ops'){
    if(!$Source -or (git -C $Source rev-parse HEAD) -cne '9e93523d15308afc4dfe6a247b8640a82958b531' -or $LASTEXITCODE){throw 'Select the pinned Kandinsky3D checkout'}
    if((git -C $Source status --porcelain --ignored -- kandinsky3d) -or $LASTEXITCODE){throw 'Upstream package changed'}
    $package=Join-Path $Source 'kandinsky3d'
    if(Get-ChildItem -LiteralPath $package -Force -Recurse|Where-Object LinkType){throw 'Linked package'}
    $flags+=Get-ReferenceMount $package '/opt/kandinsky3d'
    $flags+='--workdir=/opt/kandinsky3d/ops'
    $image=Get-ReferenceImage 'compiler:1'
    $command=@('-B','setup.py','build_ext','--build-lib=/out/lib','--build-temp=/out/temp')
}else{
    $image=Get-ReferenceImage 'flex-archive:1'
    $command=@('-B','/opt/build.py')
}
if($InspectOnly){
    "Validated $Target inputs. Offline builder $image"
    return
}
Assert-ReferenceBuildCapacity
$root=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')
$out=Join-Path $root "kandinsky-$Target-$([guid]::NewGuid().ToString('N'))"
$null=New-Item -ItemType Directory -Path $out
$flags+=Get-ReferenceMount $out '/out' -Writable
"Private build output $out"
& $pod @connection @flags $image @command
if($LASTEXITCODE){throw "$Target build failed. Preserve the output for diagnosis."}
Get-ChildItem -LiteralPath $out -File -Recurse -Filter '*.so'|Get-FileHash -Algorithm SHA256
