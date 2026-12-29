#Requires -Version 7.4
# Exercise the actual Windows executable pair without opening a visible window.
# Cancel tests early interruption. Resume proves a worker restart and restored
# step. With -ResumeTexture it interrupts the final sampler instead, then
# verifies a full resumed export. Complete exercises export and rebake.
[CmdletBinding()]
param(
    [ValidateSet('Cancel','Resume','Complete')][string]$Mode = 'Cancel',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run = [guid]::NewGuid().ToString('N'),
    [ValidateRange(0,2147483647)][int]$Seed=42,
    [switch]$KeepProbeOutputs,
    [switch]$VolumeRevision,
    [switch]$PecRevision,
    [switch]$BandRevision,
    [switch]$RequireSharedWeights,
    [switch]$ResumeTexture,
    [switch]$ContinueCancelled,
    [switch]$TemporaryOutput,
    [ValidateSet('native-cpu','native-cuda','native-cuda-full','native-cuda-bf16','native-cuda-bf16-vae','native-cuda-session')][string]$Backend='native-cpu',
    [string]$Executable,
    [string]$Fixture=(Join-Path $PSScriptRoot '..\..\teamy-docs\.scratch\trellis\caddy-input\input.png')
)
$ErrorActionPreference='Stop'
if (!$Executable) { $Executable = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh }
Set-StrictMode -Version Latest
$Executable=(Resolve-Path -LiteralPath $Executable).Path
$Fixture=(Resolve-Path -LiteralPath $Fixture).Path
$allCuda=$Backend -in 'native-cuda-full','native-cuda-bf16','native-cuda-bf16-vae','native-cuda-session'
$cuda=$allCuda -or $Backend -eq 'native-cuda'
$session=$Backend -eq 'native-cuda-session'
$vae=$session -or $Backend -eq 'native-cuda-bf16-vae'
$bf16=$vae -or $Backend -eq 'native-cuda-bf16'
$format=if($vae){6}else{5}
if ($ResumeTexture -and (!$session -or $Mode -ne 'Resume' -or $Seed -ne 42)) {
    throw 'Texture recovery is qualified for the seed 42 native CUDA session in Resume mode'
}
$checkpointStage=if ($ResumeTexture) {'Texture'} else {'Structure'}
$checkpointEvaluation=if ($ResumeTexture) {'warp-fixed-fma'} else {'warp-euler-fma'}
$checkpointTokens=if ($ResumeTexture) {13469} else {4096}
if ($RequireSharedWeights -and (!$session -or $Mode -ne 'Complete')) {throw 'Use the complete native CUDA session for a verified single-read test'}
if ($BandRevision -and !$PecRevision) {throw 'The Narrow band control follows the PEC control'}
if ($PecRevision -and !$VolumeRevision) {throw 'PEC follows the three volume revision controls'}
if ($VolumeRevision -and (!$vae -or $Seed -ne 42 -or $Mode -ne 'Complete')) {throw 'Use the seed 42 VAE complete run for the three qualified export revisions'}
$hash=(Get-FileHash -LiteralPath $Fixture -Algorithm SHA256).Hash
if ($hash -ne '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9') {
    throw 'Use only the qualified synthetic PNG in this test'
}
$steam=Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue
if ($steam) { throw 'A Steam app is running. Deferring the CPU test.' }
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$root=Join-Path $base "native-worker-$Run"
if ($ContinueCancelled) {
    if ($Mode -ne 'Resume' -or !$session -or !$PSBoundParameters.ContainsKey('Run')) {
        throw 'Continuing needs an explicit cancelled session run in Resume mode'
    }
    # Reopen only a private, interrupted test. Do not reuse a running profile
    # or a directory with an earlier retry or a redirected path.
    foreach ($child in '','profile','profile/jobs','profile/worker.json','job.json') {
        $item=Get-Item -LiteralPath (Join-Path $root $child) -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Redirected test profile'}
    }
    if ((Test-Path -LiteralPath (Join-Path $root 'resumed.json')) -or
        (Test-Path -LiteralPath (Join-Path $root 'jobs.png')) -or
        @(Get-ChildItem -Directory -Force -LiteralPath (Join-Path $root 'profile/jobs')).Count -ne 1) {
        throw 'The interrupted run must contain just the first cancelled job'
    }
} elseif (Test-Path -LiteralPath $root) { throw "Run already exists at $root" }
if ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($root)).AvailableFreeSpace -lt 2GB) {
    throw 'Insufficient free space for a worker test'
}
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
if ($cuda) {
    $initial=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $Executable -Stage pipeline
}
if (!$ContinueCancelled) {
    $null=New-Item -Path $root -ItemType Directory
    if ($cuda) {$initial|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $root 'admission.json') -Encoding utf8NoBOM}
}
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
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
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
            if ($key -like 'decode-*') {
                $receipt=Get-Content -Raw -LiteralPath (Join-Path $destination 'decode.json')|ConvertFrom-Json -Depth 32
                $cache=$receipt.PSObject.Properties['cached_source_bytes']
                if ($receipt.PSObject.Properties['layers']) {throw "Unexpected activation observers in worker pass $key"}
                $mode=$receipt.PSObject.Properties['batch']
                $rows=2048
                if ($vae -and $key -ne 'decode-Cascade') {
                    if (!$mode -or $mode.Value -ne 'grid'){throw "Expected whole-grid projections in $key"}
                    $rows=3670016
                } elseif ($mode) {throw "Unexpected profiling mode in $key"}
                if ($bf16) {
                    $precision=if ($vae){'bf16'}else{'f32'}
                    $bound=if ($key -eq 'decode-Cascade'){64MB}else{448MB}
                    if (!$cache -or $cache.Value -le 0 -or $cache.Value -gt $bound -or $receipt.host_page_rows -ne $rows -or $receipt.precision -ne $precision) {
                        throw "Wrong cached decoder receipt in $key"
                    }
                } elseif ($cache) {throw "Unexpected source cache in $key"}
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
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
    $idleSeconds=if ($Mode -eq 'Complete') {90} else {30}
    if ($ContinueCancelled) {
        $status=Get-Content -LiteralPath (Join-Path $env:TEAMY_MESH_HOME 'worker.json') -Raw|ConvertFrom-Json
        if ($status.running -or $status.reason -or $status.backend -ne $Backend -or !$status.generation -or
            (Invoke-MeshWorkerTest worker status).running -or @(Invoke-MeshWorkerTest window list).Count) {
            throw 'Expected a cleanly retired test owner'
        }
        $id=(Get-Content -LiteralPath (Join-Path $root 'job.json') -Raw|ConvertFrom-Json -Depth 64).id
        if ($id -cnotmatch '^[0-9a-f]{32}$') {throw 'Incorrect source revision'}
        $inputFolder=Join-Path $env:TEAMY_MESH_HOME "jobs/$id"
        foreach ($child in '','state.json','request.json','source','flow-Structure.resume') {
            $item=Get-Item -LiteralPath (Join-Path $inputFolder $child) -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Redirected test revision'}
        }
        $output=Join-Path $root 'published'
        $request=Get-Content -LiteralPath (Join-Path $inputFolder 'request.json') -Raw|ConvertFrom-Json
        $job=Invoke-MeshWorkerTest job status --id $id
        if ($request.generation -cne $status.generation -or $request.recovery_id -cne $id -or
            $request.output -ine $output -or $request.input_sha256 -ne $hash -or $request.settings.seed -ne $Seed -or
            $job.backend -cne $Backend -or $job.id -cne $id -or $job.state -ne 'cancelled' -or
            (Get-FileHash -LiteralPath (Join-Path $inputFolder 'source')).Hash -ne $hash -or
            (Test-Path -LiteralPath $output)) {throw 'Cancelled job does not match the synthetic input and output'}
        $cancelled=$true
        $window=(Invoke-MeshWorkerTest window open --headless --image $Fixture --output $output --width 1240 --height 800).id
    } else {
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
        $preset=Invoke-MeshWorkerTest studio settings --window $window --preset iterate --variant turbo --seed $Seed
        $choice=$preset.studio.tabs[0].settings
        if ($choice.exporter -ne 'rust' -or $choice.seed -ne $Seed -or $choice.triangles -ne 20000) {throw 'Preset or backend mismatch'}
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
                $measured=[ordered]@{elapsed_ms=$job.elapsed_ms;state=$job.state;stage=$job.stage;progress=$job.progress;step=$job.stage_progress;checkpoint=$job.last_checkpoint}
                if ($job.gpu_stages.Count) { $measured.last_gpu_stage=$job.gpu_stages[-1] }
                $line=ConvertTo-Json -InputObject $measured -Depth 24 -Compress
                Add-Content -LiteralPath (Join-Path $root 'progress.ndjson') -Value $line -Encoding utf8NoBOM
                Write-Host ("{0:n1}s  {1}" -f $elapsed.Elapsed.TotalSeconds,$last)
            }
            if ($job.state -in 'succeeded','failed','partial','cancelled') {break}
            # The device encoder can finish before another polling interval.
            # Use actual bytes verified during its first load as an early signal.
            $loadingDino=$allCuda -and $job.gpu_stages.Count -eq 0 -and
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
            $committed=$cuda -and $job.last_checkpoint -and $job.last_checkpoint.stage -eq $checkpointStage -and $job.last_checkpoint.completed -eq 1
            if ($Mode -eq 'Resume' -and !$cancelled -and ($committed -or $job.stage -like "$checkpointStage *step 2/12 *block *")) {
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
    }
    if ($Mode -in 'Cancel','Resume') {
        if (!$cancelled -or $job.state -ne 'cancelled' -or $job.result -or (Test-Path -LiteralPath $output)) {throw "Cancellation failed $($job.state) $($job.error)"}
        if ($Mode -eq 'Resume') {
            $first=$job.last_checkpoint
            if (!$first -or $first.stage -ne $checkpointStage -or $first.completed -notin 1,2 -or $first.total -ne 12 -or $first.restored) {
                throw 'The original job did not report a newly saved step'
            }
            $packet=Join-Path $env:TEAMY_MESH_HOME "jobs\$id\flow-$checkpointStage.resume"
            $receipt=Get-FileHash -LiteralPath $packet -Algorithm SHA256
            $header=Get-Content -LiteralPath $packet -Encoding utf8 -TotalCount 1 | ConvertFrom-Json
            if ($header.cuda -ne ($cuda)) {throw 'The checkpoint device is incorrect'}
            if ($bf16 -and ($header.precision -ne 'bf16' -or $header.format -ne $format -or $header.evaluation -ne $checkpointEvaluation)) {
                throw 'Wrong BF16 checkpoint identity'
            }
            # The texture sampler advances the job seed by one. Use the public
            # plan for both stages and verify the job retained its own seed.
            $schedule=@(Invoke-MeshWorkerTest model schedule --variant turbo --seed $Seed)
            $plan=@($schedule | Where-Object stage -eq $checkpointStage)
            if ($schedule.Count -ne 4 -or $plan.Count -ne 1 -or $plan[0].steps.Count -ne $first.total -or
                $job.settings.seed -ne $Seed -or $header.stage -ne $checkpointStage -or $header.tokens -ne $checkpointTokens -or
                $header.completed -ne $first.completed -or $header.seed -ne $plan[0].seed) {
                throw 'Recovery state differs from the original receipt or scheduled stage seed'
            }
            if ($session -and ($job.gpu_stages.Count -lt 1 -or $job.gpu_stages[0].session_pid -lt 1 -or $job.gpu_stages[0].session_pid -eq $status.pid)) {throw 'Missing session encoder receipt before cancellation'}
            $nextStep=$first.completed+1
            $expectedBlocks=if ($ResumeTexture) {30*(12-$first.completed)} else {630-60*$first.completed}
            if ($ResumeTexture) {
                if (($job.gpu_stages.stage -join ',') -cne 'Dino,Structure,DecodeStructure,Shape512,DecodeCascade,Shape1024,DecodeSurface' -or
                    $job.gpu_stages[5].attention_layout -cne 'batched' -or
                    $header.occupancy_sha256 -cne '7b27485a124c3fa39ce4e25ffdf43c99e9350e1b76523907b55c6412f9fec201' -or
                    $header.shape_sha256 -cne 'a5d927efa94516f949ce4f46f1e809612ab6bec0a00a4c224ac0686066f62fa5') {
                    throw 'Mismatched saved texture dependencies'
                }
                Write-Host "Saved texture step $($first.completed) after seven completed GPU passes"
            }
            if (!$ContinueCancelled) {
                $state=Invoke-MeshWorkerTest worker status
                if ($state.generation -ne $owner) {throw 'Worker changed before restart'}
                $stopped=Invoke-MeshWorkerTest worker stop
                if ($stopped.running) {throw 'Original worker stayed active'}
            }
            & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
            & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
            if ($cuda) { $null=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $Executable -Stage pipeline }
            $original=$status.generation
            $state=Invoke-MeshWorkerTest worker start --backend $Backend --capacity 2 --idle-seconds $idleSeconds
            $owner=$state.generation
            if (!$state.running -or $state.loaded -or $owner -eq $original) {throw 'Cold restart failed'}
            $retried=Invoke-MeshWorkerTest job retry --id $id
            if (!$retried.id -or $retried.id -eq $id) {throw 'Retry must create a distinct job'}
            $limit=[DateTime]::UtcNow.AddMinutes(12)
            $observed=$null
            do {
                $retried=Invoke-MeshWorkerTest job progress --id $retried.id
                if ($retried.stage -match "^$checkpointStage .*step ([0-9]+)/12 .*block " -and [int]$Matches[1] -lt $nextStep) {
                    throw 'The retry repeated a committed step'
                }
                if (!$observed -and $retried.stage -like "$checkpointStage *step $nextStep/12 *block *") {
                    if ($retried.stage_progress.items_total -ne $expectedBlocks) {throw 'Remaining work was not adjusted after resume'}
                    $step=$retried.last_checkpoint
                    if (!$step -or $step.stage -ne $checkpointStage -or $step.completed -ne $first.completed -or $step.total -ne 12 -or !$step.restored) {
                        throw 'The retry did not report the restored checkpoint'
                    }
                    $observed=$retried
                    if ($ResumeTexture) {
                        if (($retried.gpu_stages.stage -join ',') -cne 'Dino,DecodeStructure,DecodeCascade,DecodeSurface' -or
                            $retried.stage_progress.bytes_total -ne (12-$first.completed)*$checkpointTokens*32*4) {
                            throw 'A completed flow ran again or the remaining texture bytes were incorrect'
                        }
                        Write-Host "Resumed texture step $nextStep with $expectedBlocks remaining network blocks"
                    } else {
                        $null=Invoke-MeshWorkerTest job cancel --id $retried.id
                    }
                }
                if ([DateTime]::UtcNow -gt $limit) {throw 'Timed out waiting for the resumed stage'}
                if ($cuda -and !$observed) { Start-Sleep -Milliseconds 50 } else { Start-Sleep -Milliseconds 400 }
            } until ($retried.state -in 'failed','partial','succeeded','cancelled')
            if (!$observed) {throw "No restored $checkpointStage progress. $($retried.error)"}
            if ($ResumeTexture) {
                if ($retried.state -cne 'succeeded' -or !$retried.result -or
                    ($retried.gpu_stages.stage -join ',') -cne 'Dino,DecodeStructure,DecodeCascade,DecodeSurface,Texture,DecodeTexture' -or
                    @($retried.gpu_stages.session_pid|Sort-Object -Unique).Count -ne 1) {
                    throw "Expected the resumed texture job to finish with six GPU passes. $($retried.error)"
                }
                foreach ($device in $retried.gpu_stages) {
                    & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device -RequireLimit
                }
                $texturePass=$retried.gpu_stages[4]
                $artifact=$retried.result
                if ($texturePass.attention_layout -cne 'batched' -or
                    $texturePass.flow_transfer.file_read_bytes -ne 10338297744 -or
                    $texturePass.flow_transfer.uploaded_tensors -ne 640 -or $texturePass.flow_transfer.uploaded_bytes -ne 2584605760 -or
                    $texturePass.flow_transfer.retained_host_bytes -ne 0 -or $artifact.reused_decode -or
                    $artifact.sha256 -cne '7169297e0f90cfe8f912d359f4034945cf2ef919b03dd58c7ab33b57d27c8ed2' -or
                    $artifact.path -ine (Join-Path $output $retried.id 'review.glb') -or
                    (Get-FileHash -LiteralPath $artifact.path).Hash -ne $artifact.sha256) {
                    throw 'Resume did not reproduce the independently retained native GLB'
                }
            } elseif ($retried.state -ne 'cancelled' -or $retried.result -or (Test-Path -LiteralPath $output)) {
                throw "Unexpected retry outcome $($retried.state) $($retried.error)"
            }
            # Fast paired CUDA can commit the next step between the restored block
            # notification and cancellation. The packet and terminal receipt
            # must describe exactly the same durable state in either case.
            if ($session -and ($retried.gpu_stages.Count -lt 1 -or $retried.gpu_stages[0].session_pid -lt 1 -or $retried.gpu_stages[0].session_pid -eq $state.pid)) {throw 'Missing resumed session encoder receipt'}
            $lastStep=$retried.last_checkpoint
            $raw=[IO.File]::ReadAllBytes($packet)
            $split=[Array]::IndexOf($raw,[byte]10)
            if ($split -lt 2 -or $split -gt 8192) { throw 'Corrupt recovery header' }
            $after=[Text.Encoding]::UTF8.GetString($raw,0,$split) | ConvertFrom-Json
            $count=$raw.Length-$split-1
            $payload=[byte[]]::new($count)
            [Array]::Copy($raw,$split+1,$payload,0,$count)
            $sha=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($payload))
            if ($ResumeTexture -and ($after.completed -ne 12 -or
                $after.latent_sha256 -cne 'ea553956174476eb96b711bf61d3a10984d91a0b0134e0b4c20a8564678e9530')) {
                throw 'Resumed texture endpoint differs from the independent trace'
            }
            if (!$lastStep -or $lastStep.stage -ne $checkpointStage -or $lastStep.total -ne 12 -or
                (!$ResumeTexture -and $lastStep.completed -notin $first.completed,$nextStep) -or $lastStep.completed -ne $after.completed -or
                ($lastStep.completed -eq $first.completed) -ne $lastStep.restored -or
                $count -ne ($checkpointTokens*32*4) -or $sha -ne $after.latent_sha256) {
                throw 'Terminal receipt and durable recovery packet disagree'
            }
            foreach($key in $header.PSObject.Properties.Name) {
                if ($key -notin 'latent_sha256','completed' -and $header.$key -cne $after.$key) {
                    throw "Checkpoint identity changed on retry ($key)"
                }
            }
            if ($lastStep.restored -and $receipt.Hash -ne (Get-FileHash -LiteralPath $packet -Algorithm SHA256).Hash) {
                throw 'An untouched recovery packet changed'
            }
            [ordered]@{before=$original;after=$owner;checkpoint=$header;resumed=$observed;terminal=$retried;final_checkpoint=$after} |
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
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
        $second=Invoke-MeshWorkerTest job submit --image $Fixture --seed $Seed --variant turbo --preset preview --output $output
        $limit=[DateTime]::UtcNow.AddMinutes(5)
        Save-MeshTestProbes
        $result=Invoke-MeshWorkerTest job result --id $id
        & (Join-Path $PSScriptRoot 'Assert-MeshExportTiming.ps1') -Timing $result.export_timing -StageSeconds $result.stage_seconds.'native GLB export'
        if ((Get-FileHash -LiteralPath $result.path -Algorithm SHA256).Hash -ne $result.sha256) {throw 'Output digest mismatch'}
        $reopen=Invoke-MeshWorkerTest inspect --glb $result.path --overlaps
        $expectedFile=if ($reopen.review.Count){'review.glb'}else{'model.glb'}
        if (($result.inspection.overlaps | ConvertTo-Json -Depth 16 -Compress) -cne ($reopen.overlaps | ConvertTo-Json -Depth 16 -Compress) -or
            ($result.review -join ',') -cne ($reopen.review -join ',') -or
            (Split-Path -Leaf $result.path) -cne $expectedFile) {throw 'Generated intersection review changed after publication'}
        if ($reopen.triangles -ne $result.inspection.triangles -or $reopen.embedded_maps.Count -ne 2) {throw 'Read-back mismatch'}
        if ($cuda) {
            if (($result.gpu_stages|ConvertTo-Json -Depth 10 -Compress) -cne ($job.gpu_stages|ConvertTo-Json -Depth 10 -Compress)) {
                throw 'Terminal snapshot lost completed GPU measurements'
            }
            if ($session) {
                & (Join-Path $PSScriptRoot 'Assert-MeshFlowTransfers.ps1') -Measurements $result.gpu_stages -RequireReuse:$RequireSharedWeights
            }
            $sessionProcess=$null
            foreach($device in $result.gpu_stages) {
                $sessionId=$device.PSObject.Properties['session_pid']
                if ($session) {
                    if (!$sessionId -or $sessionId.Value -lt 1 -or $sessionId.Value -eq $status.pid -or
                        ($sessionProcess -and $sessionId.Value -ne $sessionProcess)) {throw 'Expected a single supervised CUDA child for all nine stages'}
                    $sessionProcess=$sessionId.Value
                } elseif ($sessionId) {throw 'Unexpected shared device owner'}
                & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device -RequireLimit
                $cache=$device.PSObject.Properties['attention_cache_bytes']
                if ($vae -and $device.stage -in 'Shape1024','Texture') {
                    if (!$job.volume -or $job.volume.side -ne 64 -or !$cache -or
                        $cache.Value -ne $job.volume.occupied*3*12*128*2) {throw 'Missing or invalid attention cache size'}
                    $layout=if ($session){'batched'}else{'qkv'}
                    if ($device.attention_layout -cne $layout){throw 'Unexpected high-resolution page layout'}
                    $residual=$device.PSObject.Properties['residual_page_bytes']
                    if ($session -and (!$residual -or $residual.Value*3 -ne $cache.Value)) {throw 'Missing residual pages'}
                    if (!$session -and $residual) {throw 'Unexpected residual pages'}
                    if ($job.volume.occupied -gt 13422 -and
                        ($job.volume.occupied -ne 13469 -or $job.volume.sha256 -ne '7b27485a124c3fa39ce4e25ffdf43c99e9350e1b76523907b55c6412f9fec201')) {
                        throw 'Unqualified high-resolution grid'
                    }
                } elseif ($cache) {throw 'Unexpected attention cache'}
            }
            $expected=if ($allCuda) {
                'Dino,Structure,DecodeStructure,Shape512,DecodeCascade,Shape1024,DecodeSurface,Texture,DecodeTexture'
            } else {
                'Structure,Shape512,DecodeCascade,Shape1024,DecodeSurface,Texture,DecodeTexture'
            }
            if (($result.gpu_stages.stage -join ',') -cne $expected -or
                @($result.gpu_stages|Where-Object {$_.peak_reserved_bytes -le 0 -or $_.incremental_reserved_bytes -ne $_.peak_reserved_bytes}).Count) {
                throw 'Missing native CUDA stage measurements'
            }
        }
        if ($result.warm -or $result.reused_decode -or $result.reused_index -ne $false -or $result.reused_surface -ne $false) {throw 'First request unexpectedly came from cache'}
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
        & (Join-Path $PSScriptRoot 'Assert-MeshExportTiming.ps1') -Timing $revision.result.export_timing -StageSeconds $revision.result.stage_seconds.'native GLB export'
        if ($revision.result.gpu_stages.Count -or $revision.gpu_stages.Count -or $revision.volume -or $revision.last_checkpoint -or !$revision.result.warm -or !$revision.result.reused_decode -or !$revision.result.reused_index -or $revision.result.reused_surface -ne $false -or $revision.settings.triangles -ne 8000 -or $revision.result.inspection.texture_size[0] -ne 512) {
            throw 'The second export did not reuse the decoded geometry, materials and index'
        }
        $revision | ConvertTo-Json -Depth 60 | Set-Content -LiteralPath (Join-Path $root 'revision.json') -Encoding utf8NoBOM
        if ($VolumeRevision) {
            # These are fresh export jobs on the cached pair. Crossing from the
            # normalized contour to the fixed frame must rebuild the index once.
            $methods=@('volume','vertex','solid')
            if ($PecRevision) {$methods+='pec'}
            if ($BandRevision) {$methods+='band'}
            foreach ($method in $methods) {
                $surface=if ($method -eq 'band') {'band'} elseif ($method -in 'solid','pec') {'solid'}else{'closing'}
                $layout=if ($method -in 'pec','band') {'pec'}else{'planar'}
                $sampling=if ($method -eq 'vertex') {'vertex'}else{'volume'}
                & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
                & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
                $status=Invoke-MeshWorkerTest worker status
                if (!$status.loaded -or $status.generation -ne $owner) {throw 'Lost warm model owner'}
                $task=Invoke-MeshWorkerTest job submit --image $Fixture --seed $Seed --variant turbo --exporter rust --preset iterate --surface-preset $surface --material-sampling $sampling --uv-mode $layout --output $output
                $cutoff=[DateTime]::UtcNow.AddMinutes(5)
                do {
                    Start-Sleep -Milliseconds 420
                    $extra=Invoke-MeshWorkerTest job status --id $task.id
                    if ($extra.state -in 'failed','partial','cancelled') {throw "Failed material revision $($extra.error)"}
                    if ($extra.gpu_stages.Count -or $extra.stage -like 'DINOv3*' -or $extra.stage -like 'Structure *' -or
                        [DateTime]::UtcNow -gt $cutoff) {
                        $null=Invoke-MeshWorkerTest job cancel --id $task.id
                        throw 'Expected a bounded CPU-only material revision'
                    }
                } until ($extra.state -eq 'succeeded')
                $extra | ConvertTo-Json -Depth 60 | Set-Content -LiteralPath (Join-Path $root "revision-$method.json") -Encoding utf8NoBOM
                $sha=if ($method -eq 'band') {'d158cc307261027a4e750ad100ff1bb46895535e1235b74dca0bbc11e0fa316c'} elseif ($method -eq 'pec') {'f50916497b95ec0e30a1c96a37bbf9a6ebf910ea20f4685a576c35a7ff80eea7'} elseif ($method -eq 'solid') {'1692d53bd3463b220e39055c582044a020326c0df69656c8dcae91c639822b6f'} elseif ($method -eq 'volume') {'f90d83b4fb49bbbd8db4d9a67088471f10f83e066ec79b5edb492bd7cf5c12a4'} else {'a8f52f267aef6fbe1db3ad00e2bea9fb9ceafd1bbe7b84534c41b3bf50a3dafd'}
                & (Join-Path $PSScriptRoot 'Assert-MeshExportTiming.ps1') -Timing $extra.result.export_timing -StageSeconds $extra.result.stage_seconds.'native GLB export'
                $surfaceHit=$method -in 'vertex','pec'
                if ($extra.result.reused_surface -ne $surfaceHit -or
                    ($extra.result.export_timing.phases.name -ccontains 'Reusing reduced surface') -ne $surfaceHit) {
                    throw "Unexpected reduced surface cache state for $method"
                }
                $detail=$extra.result.postprocess
                if ($extra.result.sha256 -ne $sha -or (Get-FileHash -LiteralPath $extra.result.path).Hash -ne $sha -or
                    $extra.result.gpu_stages.Count -or $extra.last_checkpoint -or $extra.volume -or
                    !$extra.result.reused_decode -or !$extra.result.warm -or $extra.result.reused_index -ne ($method -ne 'volume') -or
                    $extra.settings.uv_mode -cne $layout -or $detail.mode -cne 'trim-smooth' -or $detail.contour -cne $surface -or
                    $detail.reduction -cne 'midpoint' -or $detail.midpoint_rounds -ne 11 -or
                    $detail.material_sampling -cne $sampling -or $extra.settings.material_sampling -cne $sampling -or
                    !$extra.result.inspection.overlaps.geometry.complete -or !$extra.result.inspection.overlaps.uv.complete -or
                    $extra.result.inspection.overlaps.geometry.overlapping_pairs -or $extra.result.inspection.overlaps.uv.overlapping_pairs -or
                    $extra.result.inspection.triangles -ne 20000 -or $extra.result.inspection.review.Count) {
                    throw "Incorrect geometry, material sampling or cache state on $method revision"
                }
                $indexed=Join-Path $root "$method-indexed.glb"
                $receipt=Invoke-MeshWorkerTest job export --id $task.id --part indexed --output $indexed
                if ($receipt.sha256 -ne (Get-FileHash -LiteralPath $indexed).Hash -or $receipt.bytes -ge $extra.result.inspection.bytes) {
                    throw 'Retained compact GLB did not match its receipt'
                }
                if ($method -eq 'band' -and ($detail.uv.regions -ne 53 -or $detail.uv.projected -ne 41 -or
                    $detail.uv.conformal -ne 12 -or $detail.uv.splits -ne 0 -or $detail.uv.covered_texels -ne 455495 -or
                    $detail.uv.filled_texels -ne 593081 -or $detail.solid.sites -ne 7521 -or $detail.solid.tetrahedra -ne 48160 -or
                    $receipt.sha256 -ne '387e696fda08ce18b6352336d7766a7a82059a46f93e4e065e9bb4438b744068')) {
                    throw 'Changed narrow-band surface, chart coverage or indexed result'
                }
                if ($method -eq 'pec' -and ($detail.uv.regions -ne 52 -or $detail.uv.projected -ne 38 -or
                    $detail.uv.conformal -ne 14 -or $detail.uv.splits -ne 0 -or $detail.uv.covered_texels -ne 457679 -or
                    $detail.uv.filled_texels -ne 590897 -or $detail.solid.sites -ne 7521 -or $detail.solid.tetrahedra -ne 48165 -or
                    $receipt.sha256 -ne '3ff573ae42d1fddd93d2d8a70115def114c4dd523ee9de32b271a93e1103129e')) {
                    throw 'Changed conformal chart coverage, graph cut or indexed result'
                }
                if ($method -eq 'solid' -and ($detail.solid.sites -ne 7521 -or
                    $detail.solid.tetrahedra -ne 48165 -or $receipt.sha256 -ne 'f67abc10c3db1195c2d9de94dec46638b699172c6d3bbe505fcebd8b3f60ba84')) {
                    throw 'Changed graph cut or indexed result'
                }
                $null=Invoke-MeshWorkerTest studio job --window $window --id $task.id
                $null=Invoke-MeshWorkerTest studio navigate --window $window --page viewport
                $null=Invoke-MeshWorkerTest studio view --window $window --texture-filter bilinear
                Save-MeshWorkerFrame "revision-$method"
                if ($method -in 'pec','band') {
                    $null=Invoke-MeshWorkerTest studio navigate --window $window --page export-timing
                    Save-MeshWorkerFrame "timing-$method"
                }
            }
        }
        $null=Invoke-MeshWorkerTest studio job --window $window --id $id
        $null=Invoke-MeshWorkerTest studio navigate --window $window --page viewport
        Save-MeshWorkerFrame 'generated'
        $null=Invoke-MeshWorkerTest studio navigate --window $window --page topology
        Save-MeshWorkerFrame 'audit'
        $timing=Invoke-MeshWorkerTest studio navigate --window $window --page timing
        if ($timing.studio.tabs[$timing.studio.active].page -ne 'timing') {throw 'Timing navigation failed'}
        Save-MeshWorkerFrame 'timing'
        $null=Invoke-MeshWorkerTest window resize --id $window --width 480 --height 360 --scale 2
        Save-MeshWorkerFrame 'timing-compact'
        $detailPage=Invoke-MeshWorkerTest studio navigate --window $window --page export-timing
        if ($detailPage.studio.tabs[$detailPage.studio.active].page -ne 'export-timing') {throw 'Missing export intervals page'}
        Save-MeshWorkerFrame 'export-timing-compact'
        $null=Invoke-MeshWorkerTest window resize --id $window --width 1240 --height 800 --scale 1
        Save-MeshWorkerFrame 'export-timing'
        $previousPage=Invoke-MeshWorkerTest studio back --window $window
        if ($previousPage.studio.tabs[$previousPage.studio.active].page -cne 'timing') {throw 'Export timing displaced the prior tab history'}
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
