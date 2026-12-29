#Requires -Version 7.4
# Compare two synthetic exports using the same decoder packets. No model, VM or CUDA context.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$PeerRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$folder=Join-Path $base "contour-repeat-$Run"
$trace=Join-Path $base "caddy-trace-$TraceRun/capture"
$probe=Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1'
$parts=@(& $probe -Run $TraceRun -CheckOnly -Contour -TemporaryOutput:$TemporaryOutput -Executable $mesh)
if ($parts.Count -notin 20,30) {throw 'Incomplete contour capture'}
$options=@('--reference',$trace)
$other=@(& $probe -Run $PeerRun -CheckOnly -Contour -TemporaryOutput:$TemporaryOutput -Executable $mesh)
$peer=Join-Path $base "caddy-trace-$PeerRun/capture"
if ($other.Count -notin 20,30) {throw 'Incomplete peer contour capture'}
for ($i=0;$i -lt 8;$i++) {
    if ($parts[$i].Hash -cne $other[$i].Hash) {throw 'Different terminal tensors'}
}
$options+=@('--peer',$peer)
$output=Join-Path $folder 'comparison.json'
if (!$CheckOnly) {
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $null=New-Item -Path $folder -ItemType Directory
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $text=& $mesh --output-format json model compare-contour @options
    $timer.Stop()
    if ($LASTEXITCODE) {throw 'Paired comparison failed'}
    $text|Set-Content -LiteralPath $output -Encoding utf8NoBOM
    Write-Host ("Compared exports in {0:n3} s" -f $timer.Elapsed.TotalSeconds)
}
$item=Get-Item -LiteralPath $output
if ($item.LinkType -or $item.Length -gt 1MB) {throw 'Invalid comparison receipt'}
$summary=Get-Content -LiteralPath $output -Raw|ConvertFrom-Json -Depth 32
if ($summary.reference_glb_sha256 -ne (Get-FileHash -LiteralPath "$trace/model.glb").Hash -or
    $summary.peer_glb_sha256 -ne (Get-FileHash -LiteralPath "$peer/model.glb").Hash -or
    $summary.replayed_decoders_sha256 -cne '3f755f4904eea426fe0b4f9b946664213d7ea4ea8f858704ea3e2d74beff9514') {
    throw 'Mismatched contour pair'
}
$stageNames=@('dual','split','cleanup','reduced')
for ($j=0;$j -lt 4;$j++) {
    $index=12+2*$j
    $stage=$summary.($stageNames[$j])
    $same=($parts[$index].Hash -ceq $other[$index].Hash -and $parts[$index+1].Hash -ceq $other[$index+1].Hash)
    if ($stage.exact -ne $same -or $stage.reference_points -ne [int]($parts[$index].Shape.Split('x')[0]) -or
        $stage.native_points -ne [int]($other[$index].Shape.Split('x')[0])) {throw 'Geometry comparison disagrees with packets'}
}
foreach ($name in 'cleanup','reduced') {
    $stage=$summary.$name
    $fwd=$summary.($name+'_to_peer')
    $rev=$summary.('peer_to_'+$name)
    if ($fwd.vertices -ne $stage.reference_points -or $fwd.centroids -ne $stage.reference_triangles -or
        $rev.vertices -ne $stage.native_points -or $rev.centroids -ne $stage.native_triangles -or
        $fwd.rms -lt 0 -or $rev.rms -lt 0 -or $fwd.rms -gt $fwd.peak+1e-8 -or $rev.rms -gt $rev.peak+1e-8) {
        throw 'Invalid paired distances'
    }
}
$summary
