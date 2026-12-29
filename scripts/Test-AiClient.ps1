#Requires -Version 7.4
# Run the local Teamy AI CLI against the retained caddy in a fresh Mesh profile.
# Inspection is the default and loads no model. -Generate explicitly starts
# one guarded BF16 VAE worker. Supply a trusted local CLI.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$TeamyAi,
    [switch]$TemporaryOutput,
    [switch]$Generate,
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
$workerRoot=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$base=Get-Item -LiteralPath (Join-Path $workerRoot "native-worker-$WorkerRun")
if (!$base.PSIsContainer -or $base.LinkType) {throw 'Expected a private worker run'}
$job=Get-Content -LiteralPath (Join-Path $base.FullName 'job.json') -Raw | ConvertFrom-Json -Depth 72
$id=$job.id
if ($id -cnotmatch '^[0-9a-f]{32}$' -or $job.state -ne 'succeeded' -or $job.result.id -cne $id -or
    $job.result.capability -ne 'generate-mesh' -or $job.result.inspection.triangles -ne 20000) {
    throw 'Use a completed caddy job with 20,000 triangles'
}
$known=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') | ConvertFrom-Json
$inputFile=Join-Path $base.FullName "profile/jobs/$id/source"
$filename=if($job.result.review.Count){'review.glb'}else{'model.glb'}
$model=Join-Path $base.FullName "published/$id/$filename"
if ($job.result.path -ine $model -or (Get-FileHash -LiteralPath $inputFile).Hash -ne $known.source -or
    (Get-FileHash -LiteralPath $model).Hash -ne $job.result.sha256) {throw 'Caddy input or artifact mismatch'}
$backend='inspect'
$expectedCapability='inspect-mesh'
$verb='inspect'
$source=$model
if ($Generate) {
    if ($job.result.backend -cnotin 'native-cuda-bf16-vae','native-cuda-session' -or $job.settings.variant -cne 'turbo' -or
        $job.settings.seed -ne 42 -or $job.settings.exporter -cne 'rust' -or $job.settings.remesh -ne 128 -or
        $job.settings.texture -ne 1024 -or $job.settings.triangles -ne 20000 -or
        $job.result.sha256 -cne '7169297e0f90cfe8f912d359f4034945cf2ef919b03dd58c7ab33b57d27c8ed2') {
        throw 'Use the verified BF16 VAE caddy with the default exporter settings'
    }
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $null=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage pipeline
    $backend=$job.result.backend
    $expectedCapability='generate-mesh'
    $verb='generate'
    $source=$inputFile
}
$destination=if ($Generate) {$workerRoot} else {$scratch}
$root=(New-Item -ItemType Directory -Path (Join-Path $destination "ai-client-$Run")).FullName
$glb=Join-Path $root 'checked.glb'
$keys=@('TEAMY_AI_HOME_DIR','TEAMY_AI_CACHE_DIR','TEAMY_SVG_HOME_DIR','TEAMY_SVG_CACHE_DIR',
    'TEAMY_MESH_HOME','TEAMY_TRANSCRIBER_HOME_DIR','TEAMY_FACE_HOME')
# Preserve the approved cache selection for inference, including the
# distinction between an unset environment variable and an empty path.
if (!$Generate) { $keys+='TEAMY_MESH_CACHE' }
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
    $check=@('inspect','--glb',$model)
    if ($Generate){$check+='--overlaps'}
    $expectedAudit=Invoke-MeshClientTest $mesh $check
    if ($Generate -and ($expectedAudit.overlaps.geometry.overlapping_pairs -ne 13 -or
        $expectedAudit.overlaps.uv.overlapping_pairs -or ($expectedAudit.review -join ',') -cne 'geometry_overlap')) {
        throw 'Unexpected intersection audit for the pinned standard export'
    }
    $status=Join-Path $env:TEAMY_MESH_HOME 'worker.json'
    # Use the public entry point. It selects the native sibling with the CPU
    # coordinator environment and creates a private, hidden worker.
    $owner=Invoke-MeshClientTest $mesh @('worker','start','--backend',$backend,'--capacity','2','--idle-seconds','45')
    try {
        $initial=Get-Content -LiteralPath $status -Raw|ConvertFrom-Json
        if ($initial.pid -ne $owner.pid -or $initial.generation -cne $owner.generation -or
            $initial.backend -ne $backend -or !$initial.running -or $initial.loaded) {
            throw 'Missing private Mesh worker'
        }
        $null=Invoke-MeshClientTest $ai @('config','set','--provider','teamy-mesh','--client',$mesh)
        $null=Invoke-MeshClientTest $ai @('config','validate','--provider','teamy-mesh')
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        if ($Generate) {
            $null=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage pipeline
        }
        $audit=Invoke-MeshClientTest $ai @($verb,'mesh','--file',$source,'--output',$glb)
        $audit|ConvertTo-Json -Depth 64 |Set-Content -LiteralPath (Join-Path $root 'audit.json') -Encoding utf8NoBOM
        $result=$audit.results[0].mesh
        $progress=$audit.job.progress
        if ($audit.job.state -ne 'succeeded' -or $audit.job.capability -ne $expectedCapability -or
            $progress.items_processed -ne 1 -or $progress.items_total -ne 1 -or
            $progress.bytes_processed -ne (Get-Item -LiteralPath $source).Length -or $progress.bytes_total -ne $progress.bytes_processed -or
            $result.bytes -ne (Get-Item -LiteralPath $glb).Length -or $result.vertices -ne $job.result.inspection.vertices -or
            $result.triangles -ne 20000 -or ($result.review -join ',') -cne ($expectedAudit.review -join ',') -or
            $result.sha256 -ne $job.result.sha256 -or
            (Get-FileHash -LiteralPath $glb).Hash -ne $job.result.sha256) {
            throw 'Mesh result, progress or export mismatch'
        }
        $providerId=$audit.results[0].provider_id
        if ($audit.results.Count -ne 1 -or $audit.results[0].provider -ne 'mesh' -or $providerId -cnotmatch '^[a-f0-9]{32}$') {
            throw 'Missing Mesh provider ID'
        }
        $ownerJob=Invoke-MeshClientTest $mesh @('job','status','--id',$providerId)
        $ownerJob|ConvertTo-Json -Depth 72|Set-Content -LiteralPath (Join-Path $root 'owner.json') -Encoding utf8NoBOM
        if ($ownerJob.backend -ne $backend -or $ownerJob.result.sha256 -ne $result.sha256 -or
            ($ownerJob.result.review -join ',') -cne ($result.review -join ',') -or
            $ownerJob.capability -ne $expectedCapability -or $ownerJob.state -ne 'succeeded') {
            throw 'The AI job and the owner disagree'
        }
        if ($Generate -and ($ownerJob.gpu_stages.Count -ne 9 -or $ownerJob.result.reused_decode -or $ownerJob.result.warm)) {
            throw 'Expected all nine cold guarded GPU stages'
        }
    } finally {
        $record=Get-Content -LiteralPath $status -Raw|ConvertFrom-Json
        if ($record.pid -eq $owner.pid -and $record.generation -ceq $owner.generation -and
            $record.backend -eq $backend -and $record.running) {
            $null=Invoke-MeshClientTest $mesh @('worker','stop')
        }
    }
    $end=Get-Content -LiteralPath $status -Raw|ConvertFrom-Json
    if ($end.pid -ne $owner.pid -or $end.generation -cne $owner.generation -or $end.running -or $end.reason) {
        throw 'Missing clean Mesh worker shutdown'
    }
    [pscustomobject]@{Job=$audit.job.id;ProviderJob=$providerId;Backend=$backend;Triangles=$result.triangles;Bytes=$result.bytes;Hash=$result.sha256;ElapsedMs=$progress.elapsed_ms;Folder=$root}
} finally {
    foreach($key in $old.Keys) {
        if($null -eq $old[$key]) {
            [Environment]::SetEnvironmentVariable($key,[NullString]::Value,'Process')
        } else {
            [Environment]::SetEnvironmentVariable($key,$old[$key],'Process')
        }
    }
}
