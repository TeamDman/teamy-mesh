#Requires -Version 7.4
# SPDX-License-Identifier: MPL-2.0
# Synthetic CLI qualification. The user's application profile is never opened.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$Cache,
    [Parameter(Mandatory)][Alias('Caddy')][string]$Fixture,
    [ValidateRange(0,2147483647)][int]$Seed=42,
    [switch]$ThroughStudio,
    [ValidateSet('geometry','textured')][string]$Finish='geometry',
    [ValidateRange(1000,1500000)][int]$Triangles=600000,
    [ValidateSet('none','coarse','detail','texture')][string]$CancelAfter='none',
    [ValidatePattern('^kandinsky-job-[a-f0-9]{32}$')][string]$RetryRoot,
    [ValidatePattern('^[a-f0-9]{32}$')][string]$RetryId,
    [switch]$Fresh,
    [switch]$AddTextures,
    [ValidateSet('auto','stream')][string]$TextureCache
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Resolve-TestItem([string]$Path,[bool]$Folder=$false){
    $item=Get-Item -LiteralPath $Path -Force
    if ([bool]$item.PSIsContainer -ne $Folder){throw "Unexpected item type at $Path"}
    $current=$item
    while($null -ne $current){
        if ($current.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Synthetic tests refuse redirected paths'}
        $current=if ($current -is [IO.DirectoryInfo]){$current.Parent}else{$current.Directory}
    }
    return $item.FullName
}
function Assert-TestHeadroom([int]$HostGiB) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $root,$exe,$modelCache
    $ram=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
    $free=[Math]::Min($ram.FreePhysicalMemory,$ram.FreeVirtualMemory)
    if($free -lt ($HostGiB*1MB)){throw "Deferring the synthetic job. Need $HostGiB GiB RAM and free Windows commit."}
}
function Invoke-QualificationMesh {
    $response=& $exe --output-format json @args
    if($LASTEXITCODE){throw "Mesh command failed with $LASTEXITCODE"}
    $response|ConvertFrom-Json -Depth 95
}
function Save-QualificationFrame([string]$Name){
    $file=Join-Path $root "$window-$Name.png"
    $snapshot=Invoke-QualificationMesh window capture --id $window --output $file
    if($snapshot.error){throw $snapshot.error}
    $null=Resolve-TestItem $file
}
function Submit-QualificationStudio {
    $configured=Invoke-QualificationMesh studio settings --window $window --profile kandinsky3d --seed $Seed --triangles $Triangles --kandinsky-output $Finish
    $choice=$configured.studio.tabs[$configured.studio.active].settings
    if($choice.profile -cne 'kandinsky3d' -or $choice.kandinsky.output -cne $Finish -or $choice.kandinsky.triangles -ne $Triangles -or $choice.seed -ne $Seed){
        throw 'Studio profile, finish, triangle budget or seed mismatch'
    }
    $null=Invoke-QualificationMesh studio navigate --window $window --page setup
    $null=Invoke-QualificationMesh studio admission --window $window
    Save-QualificationFrame 'setup'
    $null=Invoke-QualificationMesh studio navigate --window $window --page viewport
    $ready=Invoke-QualificationMesh studio prepare --window $window
    if ($ready.studio.tabs[$ready.studio.active].prepared.source_sha256 -ine $identity){throw 'Conditioned input differs from the synthetic source'}
    Save-QualificationFrame 'input'
    Assert-TestHeadroom 22
    $submitted=Invoke-QualificationMesh studio generate --window $window
    $jobId=$submitted.studio.tabs[$submitted.studio.active].resource.job
    if(!$jobId){throw 'Expected Studio to open a generation revision'}
    Invoke-QualificationMesh job status --id $jobId
}
function Test-QualificationRevision([object]$Receipt){
    $null=Invoke-QualificationMesh studio job --window $window --id $Receipt.id
    $null=Invoke-QualificationMesh studio navigate --window $window --page viewport
    Save-QualificationFrame 'result'
    $file=Join-Path $root "$window-export.glb"
    $null=Invoke-QualificationMesh studio export --window $window --part model --output $file
    if((Get-FileHash -LiteralPath $file).Hash -ine $Receipt.sha256){throw 'Studio export differs from worker result'}
    $null=Invoke-QualificationMesh window resize --id $window --width 950 --height 690 --scale 1.25
    foreach($page in 'topology','timing','jobs'){
        $null=Invoke-QualificationMesh studio navigate --window $window --page $page
        Save-QualificationFrame $page
    }
    $null=Invoke-QualificationMesh window resize --id $window --width 520 --height 560 --scale 1.5
    $null=Invoke-QualificationMesh studio navigate --window $window --page viewport
    Save-QualificationFrame 'compact'
    if($Finish -eq 'textured'){
        $null=Invoke-QualificationMesh studio navigate --window $window --page textures
        Save-QualificationFrame 'maps'
    }
}
function Test-MeshCapacity {
    Assert-TestHeadroom 22
    $capacity=Invoke-QualificationMesh model kandinsky-capacity --component geometry --native
    if(!$capacity.room_for_cold_start -or $capacity.safety_mib -lt 2048){throw 'GPU capacity unavailable'}
    $capacity|ConvertTo-Json -Depth 8 -Compress
}
if([bool]$RetryId -ne [bool]$RetryRoot){throw 'Select both -RetryRoot and -RetryId or neither'}
if($Fresh -and !$RetryId){throw 'Fresh requires an existing private retry source'}
if($AddTextures -and (!$RetryId -or $Fresh -or $Finish -ne 'textured' -or $CancelAfter -notin 'none','texture')){
    throw 'AddTextures requires the root and id of a successful geometry job, -Finish textured and no fresh restart'
}
if($CancelAfter -eq 'texture' -and $Finish -ne 'textured'){throw 'Texture checkpoints require -Finish textured'}
# An interrupted earlier stage can still exercise a later checkpoint.
# Wait for a newly completed checkpoint before cancelling a retry.
$exe=Resolve-TestItem $Executable
if([IO.Path]::GetFileName($exe) -cne 'teamy-mesh.exe'){throw 'Select the desktop executable'}
$null=Resolve-TestItem (Join-Path (Split-Path $exe) 'teamy-mesh-native.exe')
$modelCache=Resolve-TestItem $Cache $true
$source=Resolve-TestItem $Fixture
$identity=(Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant()
if($identity -cnotin '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9','eb10770e7e18bb3eabfce65a4da5e69c8137cb2771d968d88b76f43af404b988'){
    throw 'Expected the pinned synthetic caddy or transparent bottle'
}
$scratch=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1')
$leaf=if($RetryRoot){$RetryRoot}else{"kandinsky-job-$([guid]::NewGuid().ToString('N'))"}
$root=Join-Path $scratch $leaf
$oldHome=$env:TEAMY_MESH_HOME
$oldLimit=$env:TEAMY_MESH_TEST_RESERVE_GIB
$runtime=$null
$shapeId=$null
$window=$null
$frames=@{}
$active=$null
try {
    $env:TEAMY_MESH_TEST_RESERVE_GIB=[string][Math]::Max(10,[int]$oldLimit)
    Assert-TestHeadroom 22
    if(!$RetryId){
        $null=New-Item -ItemType Directory -Path $root -ErrorAction Stop
    }
    $root=Resolve-TestItem $root $true
    "Isolated test output $root"
    $env:TEAMY_MESH_HOME=Join-Path $root 'profile'
    if($RetryId){
        $null=Resolve-TestItem $env:TEAMY_MESH_HOME $true
        $null=Resolve-TestItem (Join-Path $env:TEAMY_MESH_HOME "jobs\$RetryId\source")
        if((Get-FileHash -LiteralPath (Join-Path $env:TEAMY_MESH_HOME "jobs\$RetryId\source")).Hash -ine $identity){throw 'Changed source'}
        if((Invoke-QualificationMesh config show).kandinsky_root -ine $modelCache){throw 'Cache changed'}
        $prior=Invoke-QualificationMesh job status --id $RetryId
        $valid=if($AddTextures){
            $prior.state -ceq 'succeeded' -and $prior.settings.kandinsky.output -ceq 'geometry'
        }else{
            ($prior.state -in 'failed','cancelled' -or ($Fresh -and $prior.state -ceq 'succeeded')) -and $prior.settings.kandinsky.output -ceq $Finish
        }
        if(!$valid -or $prior.model -ne 'kandinsky3d' -or $prior.backend -ne 'native-kandinsky' -or
           $prior.settings.seed -ne $Seed -or $prior.settings.kandinsky.triangles -ne $Triangles){
            throw 'Check the original synthetic job, seed, triangle budget, finish and terminal state'
        }
        if($AddTextures){
            $shapeId=$RetryId
        }elseif($prior.PSObject.Properties.Name.Contains('geometry_source') -and $prior.geometry_source){
            $shapeId=$prior.geometry_source.id
        }
        if($shapeId){
            if($shapeId -cnotmatch '^[a-f0-9]{32}$'){throw 'Unknown geometry source'}
            $shapeJob=Invoke-QualificationMesh job status --id $shapeId
            $parentDigest=$shapeJob.result.sha256
            $parentName=if(@($shapeJob.result.review).Count){'review.glb'}else{'model.glb'}
            $parentFile=Resolve-TestItem (Join-Path $env:TEAMY_MESH_HOME "jobs\$shapeId\$parentName")
            if((Get-FileHash -LiteralPath $parentFile).Hash -ine $parentDigest){throw 'Original shape changed'}
        }
    }
    Test-MeshCapacity
    if(!$RetryId){$null=Invoke-QualificationMesh config set --kandinsky-root $modelCache}
    if((Invoke-QualificationMesh worker status).running){throw 'Existing test worker still running'}
    if($TextureCache){
        $selection=Invoke-QualificationMesh config set --texture-cache $TextureCache
        if($selection.texture_cache -ine $TextureCache){throw 'Texture memory policy mismatch'}
    }
    $runtime=Invoke-QualificationMesh worker start --backend native-kandinsky --capacity 2
    if(!$runtime.running -or $runtime.backend -ne 'native-kandinsky'){throw 'Kandinsky worker unavailable'}
    if($ThroughStudio){
        $virtual=Invoke-QualificationMesh window open --headless --image $source --output (Join-Path $root 'exports') --width 1308 --height 832 --scale 1.5
        $window=$virtual.id
        if(!$window){throw 'Expected a private headless window'}
    }
    $first=if($AddTextures -and $ThroughStudio){
        $setupView=Invoke-QualificationMesh studio job --window $window --id $RetryId --action setup
        $tab=$setupView.studio.tabs[$setupView.studio.active]
        if($tab.settings.profile -cne 'kandinsky3d' -or $tab.page -cne 'setup'){throw 'Expected the original job worker setup'}
        Save-QualificationFrame 'job-setup'
        $view=Invoke-QualificationMesh studio job --window $window --id $RetryId --action add-textures
        $revision=$view.studio.tabs[$view.studio.active].resource.job
        if(!$revision){throw 'Expected Studio to open a texture revision'}
        Invoke-QualificationMesh job status --id $revision
    }elseif($AddTextures){
        Invoke-QualificationMesh job texture --id $RetryId
    }elseif($Fresh -and $ThroughStudio){
        $view=Invoke-QualificationMesh studio job --window $window --id $RetryId --action fresh
        $revision=$view.studio.tabs[$view.studio.active].resource.job
        if(!$revision){throw 'Expected Studio to open the new job'}
        Invoke-QualificationMesh job status --id $revision
    }elseif($Fresh){
        Invoke-QualificationMesh job retry --id $RetryId --fresh
    }elseif($RetryId){
        Invoke-QualificationMesh job retry --id $RetryId
    }elseif($ThroughStudio){
        Submit-QualificationStudio
    }else{
        Invoke-QualificationMesh job submit --model kandinsky3d --image $source --expect-sha256 $identity --seed $Seed --triangles $Triangles --kandinsky-output $Finish --output (Join-Path $root 'exports')
    }
    if($first.id -cnotmatch '^[a-f0-9]{32}$' -or $first.model -ne 'kandinsky3d'){throw 'Submission identity mismatch'}
    $active=$first.id
    if($ThroughStudio -and $RetryId){
        $null=Invoke-QualificationMesh studio job --window $window --id $active
    }
    if($Fresh -or $AddTextures){
        $request=Get-Content -LiteralPath (Join-Path $env:TEAMY_MESH_HOME "jobs\$active\request.json") -Raw|ConvertFrom-Json
        if($first.id -ceq $RetryId -or $request.recovery_id -cne $active -or $request.input_sha256 -ine $identity){
            throw 'Expected an independent chain over the same pinned input'
        }
    }
    $owner=Get-Process -Id $runtime.pid
    if ($owner.ProcessName -cne 'teamy-mesh-native'){throw 'Unexpected test worker'}
    $started=[Diagnostics.Stopwatch]::StartNew()
    $log=Join-Path $root "$active-progress.jsonl"
    $last=''
    $sent=$false
    $restored=$false
    while($true){
        $job=Invoke-QualificationMesh job status --id $active
        $step=$job.stage_progress
        $checkpoint=$null
        if($job.progress.PSObject.Properties.Name.Contains('kandinsky_checkpoint')){
            $checkpoint=$job.progress.kandinsky_checkpoint
        }
        if ($sent -and $null -ne $checkpoint -and $checkpoint.stage -eq $CancelAfter -and $checkpoint.restored){
            $restored=$true
        }
        $memory=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
        $owner.Refresh()
        if($owner.HasExited){throw 'Private worker exited before its receipt'}
        $line=[ordered]@{
            id=$active;state=$job.state;phase=$job.stage;elapsed_ms=$job.elapsed_ms;step=$step
            worker_private_mib=[Math]::Ceiling($owner.PrivateMemorySize64/1MB)
            checkpoint=$checkpoint;gpu_stages=@($job.gpu_stages).Count
            free_physical_mib=[Math]::Floor($memory.FreePhysicalMemory/1024)
            free_commit_mib=[Math]::Floor($memory.FreeVirtualMemory/1024)
        }|ConvertTo-Json -Compress -Depth 10
        Add-Content -LiteralPath $log -Value $line
        if($last -ne $job.stage){$line;$last=$job.stage}
        if($job.state -in 'queued','running','cancelling'){
            Assert-TestHeadroom 6
            if($ThroughStudio -and $job.stage -match '^Kandinsky3D (coarse|detail|texture) steps '){
                $tag=$Matches[1]
                if(!$frames[$tag] -and $step -and $step.items_done -gt 0){
                    Save-QualificationFrame "sampling-$tag"
                    $frames[$tag]=$true
                }
            }
            if($started.Elapsed.TotalMinutes -gt 65){throw 'Exceeded the synthetic qualification limit'}
            if(!$sent -and $null -ne $checkpoint -and !$checkpoint.restored -and $checkpoint.stage -eq $CancelAfter -and $checkpoint.completed -ge 5){
                if($ThroughStudio){
                    $null=Invoke-QualificationMesh studio job --window $window --id $active --action cancel
                }else{
                    $null=Invoke-QualificationMesh job cancel --id $active
                }
                $sent=$true
            }
            Start-Sleep -Seconds 3
            continue
        }
        $active=$null
        $job|ConvertTo-Json -Depth 95|Set-Content -LiteralPath (Join-Path $root "job-$($job.id).json") -Encoding utf8NoBOM
        if($sent -and $job.id -ceq $first.id -and $job.state -eq 'cancelled'){
            Test-MeshCapacity
            $next=if($ThroughStudio){
                $view=Invoke-QualificationMesh studio job --window $window --id $job.id --action retry
                $revision=$view.studio.tabs[$view.studio.active].resource.job
                if(!$revision){throw 'Expected Studio to open the verified retry'}
                Invoke-QualificationMesh job status --id $revision
            }else{
                Invoke-QualificationMesh job retry --id $job.id
            }
            if($next.id -ceq $first.id){throw 'A retry must have a new job id'}
            $active=$next.id
            if($ThroughStudio){
                $null=Invoke-QualificationMesh studio job --window $window --id $active
            }
            $log=Join-Path $root "$active-progress.jsonl"
            $last=''
            continue
        }
        if($job.state -ne 'succeeded'){
            $job.error|ConvertTo-Json -Compress
            throw "Unexpected terminal state $($job.state). Retry with -RetryRoot $leaf -RetryId $($job.id)"
        }
        $result=Invoke-QualificationMesh job result --id $job.id
        if((!$RetryId -or $Fresh) -and !$sent){
            $expected=if($shapeId){3}elseif($Finish -eq 'textured'){10}else{7}
            if(@($job.gpu_stages).Count -ne $expected -or @($result.stage_seconds.PSObject.Properties.Name -like 'restored *').Count -gt 0){
                throw 'A clean generation must run every requested stage without recovery'
            }
        }
        if($shapeId){
            $shape=$result.geometry_source
            if($shape.id -cne $shapeId -or $shape.sha256 -cne $parentDigest -or !$result.reused_surface -or
               $result.inspection.triangles -ne $shapeJob.result.inspection.triangles -or
               $result.inspection.welded_vertices -ne $shapeJob.result.inspection.welded_vertices -or
               !$result.stage_seconds.PSObject.Properties.Name.Contains('retained-geometry') -or
               (($AddTextures -or $Fresh) -and !$sent -and @($job.gpu_stages).Count -ne 3) -or
               @($job.gpu_stages|Where-Object stage -NotLike 'Kandinsky3D texture *').Count){
                throw 'Texture revision must preserve the original geometry and run only texture stages'
            }
            if((Get-FileHash -LiteralPath $parentFile).Hash -ine $parentDigest){throw 'Source mesh overwritten'}
        }
        if($result.sha256 -ine (Get-FileHash -LiteralPath $result.path).Hash){throw 'Published bytes changed'}
        $result|ConvertTo-Json -Depth 95|Set-Content -LiteralPath (Join-Path $root "result-$($job.id).json") -Encoding utf8NoBOM
        if($job.settings.seed -ne $Seed -or $job.settings.kandinsky.output -ne $Finish -or $job.settings.kandinsky.triangles -ne $Triangles){throw 'Output does not match the selected mode'}
        $textured=$job.settings.kandinsky.output -eq 'textured'
        $maps=@($result.inspection.embedded_maps)
        if($textured){
            if($maps.Count -ne 2 -or 'baseColor' -notin $maps -or 'metallicRoughness' -notin $maps){throw 'Missing PBR textures'}
        }elseif($maps.Count){throw 'Unexpected materials'}
        if($CancelAfter -ne 'none' -and (!$sent -or !$restored)){throw 'Checkpoint recovery was not observed'}
        if($ThroughStudio){Test-QualificationRevision $result}
        $result|Select-Object id,backend,model,path,sha256,stage_seconds,review|ConvertTo-Json -Compress -Depth 4
        break
    }
} finally {
    try {
        if($runtime -and $runtime.generation -ceq (Invoke-QualificationMesh worker status).generation){
            try{
                if ($active){$null=Invoke-QualificationMesh job cancel --id $active}
            }finally{
                $stopped=Invoke-QualificationMesh worker stop
                "Private test worker stopped: $(!$stopped.running)"
            }
        }
    }finally{
        try{
            if($window){$null=Invoke-QualificationMesh window close --id $window}
        }finally{
            $env:TEAMY_MESH_HOME=$oldHome
            $env:TEAMY_MESH_TEST_RESERVE_GIB=$oldLimit
        }
    }
}
