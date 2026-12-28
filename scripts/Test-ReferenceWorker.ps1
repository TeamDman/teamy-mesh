#Requires -Version 7.4
# Explicit GPU qualification. Use only the existing synthetic caddy, a quiet
# machine, and the pinned local container. No visible windows or service changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory,ParameterSetName='Generate')][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [Parameter(Mandatory,ParameterSetName='Check')][switch]$CheckOnly,
    [ValidateRange(1,4)][int]$Runs=2,
    [string]$Executable,
    [string]$Fixture=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/caddy-input/input.png')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
$Fixture=(Resolve-Path -LiteralPath $Fixture).Path
$known=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
if ((Get-Item -LiteralPath $Fixture).LinkType -or (Get-FileHash -LiteralPath $Fixture).Hash -ne $known.source) {
    throw 'Use the qualified synthetic caddy only'
}
$root=Join-Path (Split-Path $PSScriptRoot) ".scratch/reference-worker-$Run"
function Invoke-MeshReferenceTest([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $json=& $Executable --output-format json @Arguments
    if ($LASTEXITCODE) {throw "Mesh failed during $Arguments"}
    $json | ConvertFrom-Json -Depth 64
}

function Test-MeshReferenceOutput($job,[int]$i,[string]$generation) {
    $number='{0:d2}' -f $i
    if ($job.id -cnotmatch '^[0-9a-f]{32}$') {throw 'Malformed job ID'}
    $spec=Get-Content -LiteralPath (Join-Path $env:TEAMY_MESH_HOME "jobs/$($job.id)/request.json") -Raw | ConvertFrom-Json
    if ($spec.generation -cne $generation -or $spec.input_sha256 -ne $known.source -or
        $spec.settings.seed -ne 42 -or $spec.settings.variant -ne 'turbo' -or
        $spec.settings.exporter -ne 'hybrid' -or $spec.settings.triangles -ne 20000 -or
        $spec.settings.texture -ne 1024 -or $spec.settings.remesh -ne 128) {
        throw 'A request did not match the selected owner and synthetic workload'
    }
    if ($job.state -ne 'succeeded') {
        $message=if ($job.error) {$job.error.message} else {'No GLB was committed'}
        throw "Reference run $number ended $($job.state). $message"
    }
    $result=Invoke-MeshReferenceTest job result --id $job.id
    $audit=Invoke-MeshReferenceTest inspect --glb $result.path
    if ($result.sha256 -ne $job.result.sha256 -or $result.backend -ne 'reference' -or $result.warm -ne ($i -gt 1) -or
        $result.worker_ms -le 0 -or $audit.embedded_maps.Count -ne 2 -or
        $audit.triangles -ne 20000 -or $result.inspection.triangles -ne $audit.triangles -or $audit.texture_size[0] -ne 1024 -or
        (Get-FileHash -LiteralPath $result.path).Hash -ne $result.sha256) {
        throw 'Reference worker, metadata or GLB read-back mismatch'
    }
    $stages=@($result.gpu_stages)
    if (!$stages.Count -or $stages.stage -notcontains 'structure' -or $stages.stage -notcontains 'texture' -or
        $stages.stage -notcontains 'export' -or (($stages.stage -contains 'loading models') -ne ($i -eq 1))) {
        throw 'Expected independent allocator measurements and exactly one model load'
    }
    $peak=($stages |Measure-Object -Property peak_reserved_bytes -Maximum).Maximum
    [pscustomobject]@{
        Run=$i;Warm=$result.warm;ElapsedMs=$job.elapsed_ms;WorkerMs=$result.worker_ms
        PeakReservedMiB=[Math]::Ceiling($peak/1MB);Triangles=$audit.triangles
        Flags=$result.review.Count;Hash=$result.sha256
    }
}

function Confirm-MeshReferenceStop([string]$generation) {
    $status=Invoke-MeshReferenceTest worker status
    $receipt=Get-Content -LiteralPath (Join-Path $env:TEAMY_MESH_HOME 'worker.json') -Raw | ConvertFrom-Json
    if ($status.running -or $status.loaded -or $status.active -or $receipt.running -or $receipt.active -or
        $receipt.loaded -or $receipt.reason -or $receipt.generation -cne $generation -or $receipt.backend -ne 'reference') {
        throw "Unconfirmed retirement of reference generation $generation"
    }
}

if ($CheckOnly) {
    # Replay the saved, synthetic receipts without a model, device, container or new submission.
    $before=$env:TEAMY_MESH_HOME
    try {
        $env:TEAMY_MESH_HOME=(Resolve-Path -LiteralPath "$root/profile").Path
        $record=Get-Content -LiteralPath "$root/profile/worker.json" -Raw |ConvertFrom-Json
        if ($record.generation -cnotmatch '^[0-9a-f]{32}$') {throw 'Invalid worker receipt'}
        Confirm-MeshReferenceStop $record.generation
        $files=@(Get-ChildItem -LiteralPath $root -File -Filter 'job-??.json' |Sort-Object Name)
        if ($files.Count -ne $Runs) {throw 'Choose the number of runs captured in this test'}
        $ids=[Collections.Generic.HashSet[string]]::new()
        for($i=1;$i -le $Runs;$i++) {
            $job=Get-Content -LiteralPath $files[$i-1].FullName -Raw|ConvertFrom-Json -Depth 64
            if (!$ids.Add($job.id)) {throw 'Duplicate generation job ID'}
            Test-MeshReferenceOutput $job $i $record.generation
        }
        Write-Host "Verified $Runs saved reference jobs and one retired worker in $root"
    } finally { $env:TEAMY_MESH_HOME=$before }
    return
}

& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
# The reference container limit is 23 GiB. Avoid overlapping independent
# CPU model loads or testing on a host below that budget.
if (Get-Process -Name teamy-mesh-native -ErrorAction SilentlyContinue) {throw 'Defer while a Mesh CPU model owner is present'}
if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 23MB) {throw 'Need 23 GiB free host RAM for this test'}
$machines=@(podman machine list --format=json | ConvertFrom-Json | Where-Object {$_.Name -ceq $ReferenceMachine -and $_.Running})
if ($LASTEXITCODE -or $machines.Count -ne 1) {throw 'Need the selected already running WSL machine'}
$rootless=& podman --connection $ReferenceMachine info --format '{{.Host.Security.Rootless}}'
if ($LASTEXITCODE -or $rootless -cne 'true') {throw 'Rootless connection required'}
$active=@(& podman --connection $ReferenceMachine ps --format '{{.ID}}')
if ($LASTEXITCODE -or $active.Count) {throw 'Defer this comparison while another container is running'}
if (Test-Path -LiteralPath $root) {throw 'Use an unused run ID'}
$oldHome=$env:TEAMY_MESH_HOME
$owner=$null
$current=$null

try {
    # Check the ordinary profile first, including any outstanding reservations.
    $initial=Invoke-MeshReferenceTest model admission --variant turbo --exporter hybrid
    if (!$initial.eligible -or $initial.pending_mib) {throw "Defer this comparison. Pending $($initial.pending_mib) MiB. $($initial.reason)"}
    $null=New-Item -ItemType Directory -Path $root
    $env:TEAMY_MESH_HOME=Join-Path $root 'profile'
    $null=Invoke-MeshReferenceTest config set --machine $ReferenceMachine
    $null=Invoke-MeshReferenceTest config validate --variant turbo
    $budget=Invoke-MeshReferenceTest model admission --variant turbo --exporter hybrid
    $budget |ConvertTo-Json |Set-Content -LiteralPath "$root/admission.json"
    if (!$budget.eligible) {throw $budget.reason}
    $worker=Invoke-MeshReferenceTest worker start --backend reference --capacity 2 --idle-seconds 90
    $owner=$worker.generation
    if (!$worker.running -or $worker.backend -ne 'reference' -or $worker.loaded -or $worker.active) {throw 'Expected one unloaded reference worker'}
    for ($i=1; $i -le $Runs; $i++) {
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        $number='{0:d2}' -f $i
        $request=Invoke-MeshReferenceTest job submit --image $Fixture --preset iterate --variant turbo --exporter hybrid --seed 42 --triangles 20000 --remesh 128 --texture 1024 --output "$root/exports"
        $current=$request.id
        $until=[DateTime]::UtcNow.AddMinutes(15)
        $last=''
        do {
            $job=Invoke-MeshReferenceTest job progress --id $current
            if ($job.stage -ne $last) {
                $last=$job.stage
                Write-Host ("Run {0}  {1:n1}s  {2}" -f $number,($job.elapsed_ms/1000),$last)
                [ordered]@{State=$job.state;ElapsedMs=$job.elapsed_ms;Progress=$job.progress} |
                    ConvertTo-Json -Depth 10 -Compress | Add-Content -LiteralPath "$root/progress-$number.ndjson"
                & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
            }
            if ($job.state -in 'succeeded','partial','failed','cancelled') {break}
            if ([DateTime]::UtcNow -ge $until) {throw 'Reference test did not complete in 15 minutes'}
            Start-Sleep -Milliseconds 350
        } while ($true)
        $job | ConvertTo-Json -Depth 64 | Set-Content -LiteralPath "$root/job-$number.json" -Encoding utf8NoBOM
        $current=$null
        Test-MeshReferenceOutput $job $i $owner
    }
} finally {
    try {
        if ($owner) {
            $worker=Invoke-MeshReferenceTest worker status
            if ($worker.generation -eq $owner -and $worker.running) {
                try {
                    if ($current) {$null=Invoke-MeshReferenceTest job cancel --id $current}
                } finally {
                    $stopped=Invoke-MeshReferenceTest worker stop
                    if ($stopped.running) {throw 'The reference worker is still running'}
                    Confirm-MeshReferenceStop $owner
                }
            }
        }
    } finally { $env:TEAMY_MESH_HOME=$oldHome }
}
Write-Host "Reference verification receipts in $root"
