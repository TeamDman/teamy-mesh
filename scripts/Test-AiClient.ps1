#Requires -Version 7.4
# Run the local Teamy AI CLI against the retained caddy in a fresh Mesh profile.
# Neither application starts an inference backend. Supply a trusted local CLI.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$TeamyAi,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -CheckoutOnly
$client=Get-Item -LiteralPath $TeamyAi
if ($client.Name -ine 'teamy-ai.exe' -or $client.PSIsContainer -or
    ($client.Attributes -band [IO.FileAttributes]::ReparsePoint)) {throw 'Select the local Teamy AI CLI'}
$ai=$client.FullName
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$base=Get-Item -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun")
if (!$base.PSIsContainer -or $base.LinkType) {throw 'Expected a private worker run'}
$job=Get-Content -LiteralPath (Join-Path $base.FullName 'job.json') -Raw | ConvertFrom-Json -Depth 72
$id=$job.id
if ($id -cnotmatch '^[0-9a-f]{32}$' -or $job.state -ne 'succeeded' -or $job.result.id -cne $id -or
    $job.result.capability -ne 'generate-mesh' -or $job.result.inspection.triangles -ne 20000) {
    throw 'Use a completed caddy job with 20,000 triangles'
}
$known=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') | ConvertFrom-Json
$inputFile=Join-Path $base.FullName "profile/jobs/$id/source"
$model=Join-Path $base.FullName "published/$id/model.glb"
if ($job.result.path -ine $model -or (Get-FileHash -LiteralPath $inputFile).Hash -ne $known.source -or
    (Get-FileHash -LiteralPath $model).Hash -ne $job.result.sha256) {throw 'Caddy input or artifact mismatch'}
$root=(New-Item -ItemType Directory -Path (Join-Path $scratch "ai-client-$Run")).FullName
$glb=Join-Path $root 'checked.glb'
$keys=@('TEAMY_AI_HOME_DIR','TEAMY_AI_CACHE_DIR','TEAMY_SVG_HOME_DIR','TEAMY_SVG_CACHE_DIR',
    'TEAMY_MESH_HOME','TEAMY_MESH_CACHE','TEAMY_TRANSCRIBER_HOME_DIR','TEAMY_FACE_HOME')
$old=@{}
function Invoke-MeshClientTest([string]$Binary,[string[]]$Parameters) {
    $value=& $Binary --output-format json @Parameters
    if ($LASTEXITCODE) {throw "Client $([IO.Path]::GetFileName($Binary)) failed with $LASTEXITCODE"}
    $value | ConvertFrom-Json -Depth 64
}
try {
    foreach($key in $keys) {
        $old[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key,(Join-Path $root $key),'Process')
    }
    $status=Join-Path $env:TEAMY_MESH_HOME 'worker.json'
    $owner=Start-Process -FilePath $mesh -WindowStyle Hidden -PassThru -ArgumentList '--stop-after-duration','45s','worker','serve','--backend','inspect' -RedirectStandardError (Join-Path $root 'mesh.log')
    try {
        for($i=0;$i -lt 100 -and !(Test-Path -LiteralPath $status);$i++) {
            if ($owner.HasExited) {throw 'Inspection worker exited at startup'}
            Start-Sleep -Milliseconds 80
        }
        $initial=Get-Content -LiteralPath $status -Raw|ConvertFrom-Json
        if ($initial.pid -ne $owner.Id -or $initial.backend -ne 'inspect' -or !$initial.running) {
            throw 'Missing private inspection worker'
        }
        $null=Invoke-MeshClientTest $ai @('config','set','--provider','teamy-mesh','--client',$mesh)
        $null=Invoke-MeshClientTest $ai @('config','validate','--provider','teamy-mesh')
        $audit=Invoke-MeshClientTest $ai @('inspect','mesh','--file',$model,'--output',$glb)
        $audit|ConvertTo-Json -Depth 64 |Set-Content -LiteralPath (Join-Path $root 'audit.json') -Encoding utf8NoBOM
        $result=$audit.results[0].mesh
        $progress=$audit.job.progress
        if ($audit.job.state -ne 'succeeded' -or $audit.job.capability -ne 'inspect-mesh' -or
            $progress.items_processed -ne 1 -or $progress.items_total -ne 1 -or
            $progress.bytes_processed -ne $result.bytes -or $progress.bytes_total -ne $result.bytes -or
            $result.bytes -ne (Get-Item -LiteralPath $glb).Length -or $result.vertices -ne $job.result.inspection.vertices -or
            $result.triangles -ne 20000 -or $result.review.Count -or $result.sha256 -ne $job.result.sha256 -or
            (Get-FileHash -LiteralPath $glb).Hash -ne $job.result.sha256) {
            throw 'Mesh inspection, progress or export mismatch'
        }
    } finally {
        try {
            if (!$owner.HasExited -and (Test-Path -LiteralPath $status)) {
                $record=Get-Content -LiteralPath $status -Raw|ConvertFrom-Json
                if ($record.pid -eq $owner.Id -and $record.backend -eq 'inspect' -and $record.running) {
                    $null=Invoke-MeshClientTest $mesh @('worker','stop')
                }
            }
        } finally {
            if (!$owner.WaitForExit(52000)) {throw "Private test worker still active in $root"}
        }
    }
    $end=Get-Content -LiteralPath $status -Raw|ConvertFrom-Json
    if ($owner.ExitCode -or $end.pid -ne $owner.Id -or $end.running -or $end.reason) {
        throw 'Missing clean inspection worker shutdown'
    }
    [pscustomobject]@{Job=$audit.job.id;Triangles=$result.triangles;Bytes=$result.bytes;Hash=$result.sha256;ElapsedMs=$progress.elapsed_ms;Folder=$root}
} finally {
    foreach($key in $old.Keys) {[Environment]::SetEnvironmentVariable($key,$old[$key],'Process')}
}
