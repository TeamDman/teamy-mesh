#Requires -Version 7.4
# Exercise the actual Windows executable pair without opening a visible window.
# Cancel tests early interruption. Resume proves a worker restart and restored
# step. Complete runs the selected CPU or CUDA pipeline including export and rebake.
[CmdletBinding()]
param(
    [ValidateSet('Cancel','Resume','Complete')][string]$Mode = 'Cancel',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run = [guid]::NewGuid().ToString('N'),
    [switch]$KeepProbeOutputs,
    [ValidateSet('native-cpu','native-cuda','native-cuda-full')][string]$Backend='native-cpu',
    [string]$Executable,
    [string]$Fixture=(Join-Path $PSScriptRoot '..\..\teamy-docs\.scratch\trellis\caddy-input\input.png')
)
$ErrorActionPreference='Stop'
if (!$Executable) { $Executable = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh }
Set-StrictMode -Version Latest
$Executable=(Resolve-Path -LiteralPath $Executable).Path
$Fixture=(Resolve-Path -LiteralPath $Fixture).Path
$cuda=$Backend -in 'native-cuda','native-cuda-full'
$hash=(Get-FileHash -LiteralPath $Fixture -Algorithm SHA256).Hash
if ($hash -ne '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9') {
    throw 'Use only the qualified synthetic PNG in this test'
}
$steam=Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue
if ($steam) { throw 'A Steam app is running. Deferring the CPU test.' }
$root=Join-Path (Split-Path $PSScriptRoot) ".scratch\native-worker-$Run"
if (Test-Path -LiteralPath $root) { throw "Run already exists at $root" }
if ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($root)).AvailableFreeSpace -lt 2GB) {
    throw 'Insufficient free space for a worker test'
}
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
if ($cuda) {
    $initial=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $Executable -Stage pipeline
}
$null=New-Item -Path $root -ItemType Directory
if ($cuda) {$initial|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $root 'admission.json') -Encoding utf8NoBOM}
$oldProfile=$env:TEAMY_MESH_HOME
$env:TEAMY_MESH_HOME=Join-Path $root 'profile'
$owner=$null
$window=$null
$job=$null
$cancelled=$false
function Invoke-MeshWorkerTest([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $value = & $Executable --output-format json @Arguments
    if ($LASTEXITCODE) { throw "Mesh exited with $LASTEXITCODE for $Arguments" }
    $value | ConvertFrom-Json -Depth 60
}
function Save-MeshWorkerFrame([string]$Name) {
    $image=Join-Path $root "$Name.png"
    $capture=Invoke-MeshWorkerTest window capture --id $window --output $image
    if ($capture.error) { throw $capture.error }
    if ((Get-Item -LiteralPath $image).Length -lt 2048) {throw "Empty frame $Name"}
}

# Explicit diagnostic mode for this single known synthetic fixture. Limit this
# to committed numeric outputs and their receipts, never model checkpoints.
$probeRoot=Join-Path $root 'probes'
function Get-MeshProbeFiles([int]$Count) {
    for ($i=1;$i -le $Count;$i++) {
        'step-{0:d2}.f32' -f $i
        'step-{0:d2}.json' -f $i
    }
}
$probes=@{
    'flow-Structure'=@(Get-MeshProbeFiles 12)
    'flow-Shape512'=@(Get-MeshProbeFiles 4)
    'flow-Shape1024'=@(Get-MeshProbeFiles 4)
    'flow-Texture'=@(Get-MeshProbeFiles 12)
    'decode-Cascade'=@('occupancy-64.u8','decode.json')
    'decode-Surface'=@('subdivisions.bin','vertices.f32','triangles.u32','decode.json')
    'decode-Texture'=@('materials.f32','decode.json')
}
function Save-MeshTestProbes {
    if (!$KeepProbeOutputs -or $Mode -ne 'Complete' -or !$probes.Count) {return}
    $available=[IO.DriveInfo]::new([IO.Path]::GetPathRoot($root)).AvailableFreeSpace
    if ($available -lt 1GB) {return}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    foreach($profileItem in Get-ChildItem -Directory -Force -LiteralPath $env:TEAMY_MESH_HOME) {
        if ($profileItem.Name -notmatch '^\.(native|decoded)-' -or $profileItem.LinkType) {continue}
        foreach ($key in @($probes.Keys)) {
            $path=Join-Path $profileItem.FullName $key
            $sources=$probes[$key]
            if (!(Test-Path -LiteralPath (Join-Path $path $sources[-1]) -PathType Leaf)) {continue}
            $destination=Join-Path $probeRoot $key
            $null=New-Item -ItemType Directory -Force -Path $destination
            foreach($name in $sources) {
                $item=Get-Item -LiteralPath (Join-Path $path $name)
                if ($item.LinkType -or $item.Length -gt 128MB) {throw "Unexpected fixture payload $name"}
                [IO.File]::Copy($item.FullName,(Join-Path $destination $name),$false)
            }
            if ($key -eq 'flow-Shape512') {
                foreach($name in 'conditioning-512.f32','conditioning-1024.f32','occupancy-32.u8') {
                    $item=Get-Item -LiteralPath (Join-Path $profileItem.FullName $name)
                    if ($item.LinkType -or $item.Length -gt 64MB) {throw "Unexpected fixture payload $name"}
                    [IO.File]::Copy($item.FullName,(Join-Path $probeRoot $name),$false)
                }
            }
            $probes.Remove($key)
        }
    }
}

try {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    $idleSeconds=if ($Mode -eq 'Complete') {90} else {30}
    $status=Invoke-MeshWorkerTest worker start --backend $Backend --capacity 2 --idle-seconds $idleSeconds
    $owner=$status.generation
    if (!$status.running -or $status.loaded -or $status.backend -ne $Backend) {throw 'Expected a cold native worker'}
    $caps=Invoke-MeshWorkerTest capabilities
    if (!($caps.capabilities | Where-Object {$_.capability -eq 'generate-mesh' -and $_.ready})) {throw 'Missing generate-mesh capability'}
    $output=Join-Path $root 'published'
    $virtual=Invoke-MeshWorkerTest window open --headless --image $Fixture --output $output --width 1240 --height 800
    $window=$virtual.id
    $null=Invoke-MeshWorkerTest studio navigate --window $window --page setup
    Save-MeshWorkerFrame 'setup'
    $null=Invoke-MeshWorkerTest studio navigate --window $window --page input
    $preset=Invoke-MeshWorkerTest studio settings --window $window --preset iterate --variant turbo --seed 42
    $choice=$preset.studio.tabs[0].settings
    if ($choice.exporter -ne 'rust' -or $choice.seed -ne 42 -or $choice.triangles -ne 20000) {throw 'Preset or backend mismatch'}
    Save-MeshWorkerFrame 'input'
    $queued=Invoke-MeshWorkerTest studio generate --window $window
    $id=$queued.studio.tabs[-1].resource.job
    if (!$id) {throw 'Missing generation revision'}
    $last=''
    $frame=$false
    $lastGrid=0
    $elapsed=[Diagnostics.Stopwatch]::StartNew()
    while ($true) {
        $job=Invoke-MeshWorkerTest job progress --id $id
        if ($job.backend -ne $Backend -or $job.settings.exporter -ne 'rust') {throw 'Unexpected worker dispatch'}
        if ($job.stage -ne $last) {
            if ($job.state -eq 'running') {Save-MeshTestProbes}
            $last=$job.stage
            $measured=[ordered]@{elapsed_ms=$job.elapsed_ms;state=$job.state;stage=$job.stage;progress=$job.progress;step=$job.stage_progress}
            if ($job.gpu_stages.Count) { $measured.last_gpu_stage=$job.gpu_stages[-1] }
            $line=ConvertTo-Json -InputObject $measured -Depth 24 -Compress
            Add-Content -LiteralPath (Join-Path $root 'progress.ndjson') -Value $line -Encoding utf8NoBOM
            Write-Host ("{0:n1}s  {1}" -f $elapsed.Elapsed.TotalSeconds,$last)
        }
        if ($job.state -in 'succeeded','failed','partial','cancelled') {break}
        # The device encoder can finish before another polling interval.
        # Use actual bytes verified during its first load as an early signal.
        $loadingDino=$Backend -eq 'native-cuda-full' -and $job.gpu_stages.Count -eq 0 -and
            $job.stage -eq 'checking weights' -and $job.stage_progress.bytes_done -gt 0
        $transforming=$job.stage -like 'DINOv3*transformer' -and $job.stage_progress.items_done -gt 0
        if (!$frame -and ($loadingDino -or $transforming)) {
            $null=Invoke-MeshWorkerTest studio refresh --window $window
            Save-MeshWorkerFrame 'encoding'
            $null=Invoke-MeshWorkerTest window resize --id $window --width 480 --height 360 --scale 2
            Save-MeshWorkerFrame 'encoding-compact'
            $null=Invoke-MeshWorkerTest window resize --id $window --width 1240 --height 800 --scale 1
            $frame=$true
            if ($Mode -eq 'Cancel') {
                $null=Invoke-MeshWorkerTest studio job --window $window --id $id
                $null=Invoke-MeshWorkerTest job cancel --id $id
                $cancelled=$true
            }
        }
        if ($Mode -eq 'Complete' -and $job.volume -and $job.volume.side -gt $lastGrid) {
            $lastGrid=$job.volume.side
            $null=Invoke-MeshWorkerTest studio navigate --window $window --page volume
            $view=Invoke-MeshWorkerTest window snapshot --id $window
            if (!$view.volume -or $view.inspection -or $view.volume.sha256 -ne $job.volume.sha256) {throw 'Grid receipt mismatch'}
            Save-MeshWorkerFrame "volume-$lastGrid"
            $null=Invoke-MeshWorkerTest preview --job $id --output (Join-Path $root "cells-$lastGrid.png")
            $null=Invoke-MeshWorkerTest studio navigate --window $window --page viewport
        }
        # A CUDA pass can advance to the next step before another block event.
        # Cancel as soon as the first durable receipt is visible on that backend.
        $committed=$cuda -and $job.last_checkpoint -and $job.last_checkpoint.stage -eq 'structure' -and $job.last_checkpoint.completed -eq 1
        if ($Mode -eq 'Resume' -and !$cancelled -and ($committed -or $job.stage -like 'Structure *step 2/12 *block *')) {
            $null=Invoke-MeshWorkerTest job cancel --id $id
            $cancelled=$true
        }
        if ($Mode -eq 'Resume' -and $elapsed.Elapsed.TotalMinutes -gt 25) {throw 'First checkpoint took too long'}
        if ($Mode -eq 'Cancel' -and $elapsed.Elapsed.TotalMinutes -gt 5) {throw 'Native cancellation test exceeded its bound'}
        if ($Mode -eq 'Complete' -and $elapsed.Elapsed.TotalHours -gt 16) {throw 'Native run exceeded its test bound'}
        if ($Mode -eq 'Resume' -and $cuda) { Start-Sleep -Milliseconds 50 }
        elseif ($elapsed.Elapsed.TotalMinutes -gt 2) { Start-Sleep -Seconds 4 } else { Start-Sleep -Milliseconds 250 }
    }
    $job | ConvertTo-Json -Depth 60 | Set-Content -LiteralPath (Join-Path $root 'job.json') -Encoding utf8NoBOM
    if ($Mode -in 'Cancel','Resume') {
        if (!$cancelled -or $job.state -ne 'cancelled' -or $job.result -or (Test-Path -LiteralPath $output)) {throw "Cancellation failed $($job.state) $($job.error)"}
        if ($Mode -eq 'Resume') {
            $first=$job.last_checkpoint
            if (!$first -or $first.stage -ne 'structure' -or $first.completed -ne 1 -or $first.total -ne 12 -or $first.restored) {
                throw 'The original job did not report a newly saved step'
            }
            $packet=Join-Path $env:TEAMY_MESH_HOME "jobs\$id\flow-Structure.resume"
            $receipt=Get-FileHash -LiteralPath $packet -Algorithm SHA256
            $header=Get-Content -LiteralPath $packet -Encoding utf8 -TotalCount 1 | ConvertFrom-Json
            if ($header.cuda -ne ($cuda)) {throw 'The checkpoint device is incorrect'}
            if ($header.stage -ne 'structure' -or $header.completed -ne 1 -or $header.seed -ne 42) {throw 'Missing completed first step'}
            $state=Invoke-MeshWorkerTest worker status
            if ($state.generation -ne $owner) {throw 'Worker changed before restart'}
            $stopped=Invoke-MeshWorkerTest worker stop
            if ($stopped.running) {throw 'Original worker stayed active'}
            & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
            $original=$owner
            $state=Invoke-MeshWorkerTest worker start --backend $Backend --capacity 2 --idle-seconds $idleSeconds
            $owner=$state.generation
            if (!$state.running -or $state.loaded -or $owner -eq $original) {throw 'Cold restart failed'}
            $retried=Invoke-MeshWorkerTest job retry --id $id
            if (!$retried.id -or $retried.id -eq $id) {throw 'Retry must create a distinct job'}
            $limit=[DateTime]::UtcNow.AddMinutes(12)
            $observed=$null
            do {
                $retried=Invoke-MeshWorkerTest job progress --id $retried.id
                if ($retried.stage -like 'Structure *step 1/12 *block *') {throw 'The retry repeated a committed step'}
                if (!$observed -and $retried.stage -like 'Structure *step 2/12 *block *') {
                    if ($retried.stage_progress.items_total -ne 570) {throw 'Remaining work was not adjusted after resume'}
                    $step=$retried.last_checkpoint
                    if (!$step -or $step.stage -ne 'structure' -or $step.completed -ne 1 -or $step.total -ne 12 -or !$step.restored) {
                        throw 'The retry did not report the restored checkpoint'
                    }
                    $observed=$retried
                    $null=Invoke-MeshWorkerTest job cancel --id $retried.id
                }
                if ([DateTime]::UtcNow -gt $limit) {throw 'Timed out waiting for the resumed stage'}
                if ($cuda) { Start-Sleep -Milliseconds 50 } else { Start-Sleep -Milliseconds 400 }
            } until ($retried.state -in 'failed','partial','succeeded','cancelled')
            if (!$observed -or $retried.state -ne 'cancelled' -or $retried.result -or (Test-Path -LiteralPath $output)) {throw "Unexpected retry outcome $($retried.state) $($retried.error)"}
            if (!$retried.last_checkpoint.restored -or $retried.last_checkpoint.completed -ne 1) {throw 'Terminal snapshot lost the checkpoint'}
            if ($receipt.Hash -ne (Get-FileHash -LiteralPath $packet -Algorithm SHA256).Hash) {throw 'Cancellation changed the completed checkpoint'}
            [ordered]@{before=$original;after=$owner;checkpoint=$header;resumed=$observed;terminal=$retried} |
                ConvertTo-Json -Depth 60 | Set-Content -LiteralPath (Join-Path $root 'resumed.json') -Encoding utf8NoBOM
        }
    } else {
        if ($job.state -ne 'succeeded') {throw "Generation failed $($job.state) $($job.error)"}
        if ($job.last_checkpoint.stage -ne 'texture' -or $job.last_checkpoint.completed -ne 12 -or $job.last_checkpoint.restored) {
            throw 'Missing final texture checkpoint'
        }
        if ($lastGrid -ne 64 -or $job.volume.side -ne 64) {throw 'The fine occupancy grid was not retained'}
        # Queue the cache-only revision before reading back the first GLB.
        $ownerLimit=[DateTime]::UtcNow.AddSeconds(5)
        do {
            $state=Invoke-MeshWorkerTest worker status
            if ($state.generation -ne $owner -or !$state.running) {throw 'Lost the worker before rebake'}
            if (!$state.active) {break}
            Start-Sleep -Milliseconds 100
        } while ([DateTime]::UtcNow -lt $ownerLimit)
        if ($state.active -or !$state.loaded) {throw 'Lost the warm worker before rebake'}
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        $second=Invoke-MeshWorkerTest job submit --image $Fixture --seed 42 --variant turbo --preset preview --output $output
        $limit=[DateTime]::UtcNow.AddMinutes(5)
        Save-MeshTestProbes
        $result=Invoke-MeshWorkerTest job result --id $id
        if ((Get-FileHash -LiteralPath $result.path -Algorithm SHA256).Hash -ne $result.sha256) {throw 'Output digest mismatch'}
        $reopen=Invoke-MeshWorkerTest inspect --glb $result.path
        if ($reopen.triangles -ne $result.inspection.triangles -or $reopen.embedded_maps.Count -ne 2) {throw 'Read-back mismatch'}
        if ($cuda) {
            if (($result.gpu_stages|ConvertTo-Json -Depth 10 -Compress) -cne ($job.gpu_stages|ConvertTo-Json -Depth 10 -Compress)) {
                throw 'Terminal snapshot lost completed GPU measurements'
            }
            foreach($device in $result.gpu_stages) {
                & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device -RequireLimit
            }
            $expected=if ($Backend -eq 'native-cuda-full') {
                'Dino,Structure,DecodeStructure,Shape512,DecodeCascade,Shape1024,DecodeSurface,Texture,DecodeTexture'
            } else {
                'Structure,Shape512,DecodeCascade,Shape1024,DecodeSurface,Texture,DecodeTexture'
            }
            if (($result.gpu_stages.stage -join ',') -cne $expected -or
                @($result.gpu_stages|Where-Object {$_.peak_reserved_bytes -le 0 -or $_.incremental_reserved_bytes -ne $_.peak_reserved_bytes}).Count) {
                throw 'Missing native CUDA stage measurements'
            }
        }
        if ($result.warm -or $result.reused_decode) {throw 'First request unexpectedly came from cache'}
        do {
            Start-Sleep -Milliseconds 500
            $revision=Invoke-MeshWorkerTest job status --id $second.id
            if ($revision.state -in 'failed','partial','cancelled') { throw "Failed revision $($revision.error)" }
            if ($revision.stage -like 'DINOv3*' -or $revision.stage -like 'Structure *') {
                $null=Invoke-MeshWorkerTest job cancel --id $second.id
                throw 'Expected a rebake, stopped an unexpected second inference'
            }
            if ([DateTime]::UtcNow -gt $limit) {throw 'Timed out waiting for the export-only revision'}
        } until($revision.state -eq 'succeeded')
        if ($revision.result.gpu_stages.Count -or $revision.gpu_stages.Count -or $revision.volume -or $revision.last_checkpoint -or !$revision.result.warm -or !$revision.result.reused_decode -or $revision.settings.triangles -ne 8000 -or $revision.result.inspection.texture_size[0] -ne 512) {
            throw 'The second export did not reuse the decoded geometry and materials'
        }
        $revision | ConvertTo-Json -Depth 60 | Set-Content -LiteralPath (Join-Path $root 'revision.json') -Encoding utf8NoBOM
        $null=Invoke-MeshWorkerTest studio job --window $window --id $id
        $null=Invoke-MeshWorkerTest studio navigate --window $window --page viewport
        Save-MeshWorkerFrame 'generated'
        $null=Invoke-MeshWorkerTest studio navigate --window $window --page topology
        Save-MeshWorkerFrame 'audit'
    }
    $null=Invoke-MeshWorkerTest studio navigate --window $window --page jobs
    Save-MeshWorkerFrame 'jobs'
    if (Get-ChildItem -Force -Directory -LiteralPath $env:TEAMY_MESH_HOME -Filter '.native-*') {throw 'Native temporary arrays survived terminal state'}
    $deadline=[DateTime]::UtcNow.AddSeconds($idleSeconds+25)
    do{
        $state=Invoke-MeshWorkerTest worker status
        if (!$state.active -and !$state.loaded) {break}
        Start-Sleep -Milliseconds 500
    }until([DateTime]::UtcNow -gt $deadline)
    if (!$state.running -or $state.active -or $state.loaded) {throw 'Worker failed to release idle weights'}
    if (Get-ChildItem -Force -Directory -LiteralPath $env:TEAMY_MESH_HOME -Filter '.decoded-*') {throw 'Resident mesh cache survived release'}
    if ($Mode -eq 'Complete' -and $KeepProbeOutputs -and $probes.Count) {
        throw "Missing probe receipts for $($probes.Keys -join ', ')"
    }
    "Verified $Mode in $root"
} finally {
    try {
        if (Test-Path -LiteralPath $env:TEAMY_MESH_HOME) {
            $state=Invoke-MeshWorkerTest worker status
            if ($state.running -and $owner -and $state.generation -eq $owner) {
                $retired=Invoke-MeshWorkerTest worker stop
                if ($retired.running -or $retired.generation -ne $owner -or $retired.reason) {throw 'Native worker shutdown was not acknowledged'}
            } elseif ($state.running) {
                throw "Unconfirmed worker owner in $root. Left this worker untouched."
            }
        }
    } finally {
        try {
            if ($window) { $null=Invoke-MeshWorkerTest window close --id $window }
        } finally {
            $env:TEAMY_MESH_HOME=$oldProfile
        }
    }
}
