#Requires -Version 7.4
# SPDX-License-Identifier: MPL-2.0
# Run one isolated synthetic qualification stage. The desktop never calls this.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$Machine,
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Cache,
    [Parameter(Mandatory)][string]$Caddy,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$ImageId,
    [Parameter(Mandatory)][ValidateSet('encoder','geometry','texture')][string]$Stage,
    [ValidateSet('coarse','anchors','detail','decode','repair','reduction','caps','unwrap','render','maps','bake')][string]$Part,
    [string]$Ops, [string]$Flex,
    [string]$EncoderTrace, [string]$CoarseTrace, [string]$AnchorTrace,
    [string]$DetailTrace, [string]$DecodeTrace,
    [string]$RepairTrace, [string]$UvTrace, [string]$RenderTrace, [string]$MapTrace,
    [string]$ResumeTrace, [int]$ResumeStep=0,
    [ValidateRange(0,512)][int]$CaptureRound=0,
    [ValidateSet('auto','efficient')][string]$EncoderAttention='auto',
    [ValidateSet('auto','efficient')][string]$FlowAttention='auto'
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$probe=Join-Path $repo 'reference\kandinsky\probes'
$activity=Join-Path $repo 'scripts\Assert-MeshTestActivity.ps1'
$exe=(Get-Item -LiteralPath $Executable -Force)
if ($exe.Name -cne 'teamy-mesh.exe' -or ($exe.Attributes -band [IO.FileAttributes]::ReparsePoint)){throw 'Point to the checked Mesh desktop binary'}
$exe=$exe.FullName
$pod=(Get-Command podman.exe -CommandType Application | Select-Object -First 1).Source
$connection=@('--connection',$Machine)
if($Machine -notmatch '^[a-zA-Z0-9][a-zA-Z0-9._-]*$'){throw 'Invalid machine'}
if ((& $pod @connection info --format '{{.Host.Security.Rootless}}') -cne 'true' -or $LASTEXITCODE){throw 'Machine must already be running and rootless'}
& $pod @connection image exists $ImageId
if($LASTEXITCODE){throw 'Provide the verified local runtime image ID'}
if ((git -C $Source rev-parse HEAD) -cne '9e93523d15308afc4dfe6a247b8640a82958b531' -or $LASTEXITCODE){throw 'Use the checked upstream revision'}
if ((git -C $Source status --porcelain --ignored -- kandinsky3d) -or $LASTEXITCODE){throw 'Upstream package changed'}
$package=Join-Path $Source 'kandinsky3d'
if ((Get-Item -LiteralPath $package -Force).LinkType -or (Get-ChildItem -LiteralPath $package -Force -Recurse|Where-Object LinkType)){throw 'Linked package'}
if ((Get-FileHash -LiteralPath $Caddy).Hash -ine '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9'){throw 'Expected synthetic caddy'}
function Get-OracleBind([string]$local,[string]$destination,[switch]$Writable){
    $info=Get-Item -LiteralPath $local -Force
    $full=$info.FullName
    if($info.LinkType -or $full.Contains(',') -or $full -notmatch '^([A-Za-z]):\\(.+)$'){throw 'Provide local non-linked paths without commas'}
    $linux='/mnt/'+$Matches[1].ToLowerInvariant()+'/'+$Matches[2].Replace('\','/')
    $mode=if($Writable){'rw'}else{'ro'}
    "--mount=type=bind,src=$linux,target=$destination,$mode"
}
function Get-OracleBoard {
    & $activity
    $json=& $exe --output-format json model kandinsky-capacity --component $Stage
    if($LASTEXITCODE){throw 'Board or user activity check failed'}
    $sample=$json|ConvertFrom-Json
    if($sample.component -ne $Stage -or $sample.safety_mib -lt 2048 -or $sample.total_mib -ne 24564){throw 'Unexpected capacity receipt'}
    $sample
}
function Assert-OracleColdStart {
    $s=Get-OracleBoard
    $ram=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
    if([math]::Min($ram.FreePhysicalMemory,$ram.FreeVirtualMemory) -lt (($hostLimit+6)*1MB)){throw 'Insufficient host RAM or virtual memory headroom'}
    if($s.blocker){throw "Deferred $Stage. GPU activity ($($s.blocker))."}
    if(!$s.room_for_cold_start){throw "Deferred $Stage. Need $($s.required_free_mib) MiB including reserve. Available $($s.board_free_mib) MiB at $($s.utilization_percent)% load."}
    $s
}
function Get-OracleDrivers {
    foreach($attempt in 1..3){
        $found=@(& $pod machine ssh $Machine 'ls -d /usr/lib/wsl/drivers/nv*/libcuda.so.1.1')
        if($LASTEXITCODE -or $found.Count -ne 0){break}
    }
    if($LASTEXITCODE -or $found.Count -ne 1 -or $found[0].Trim() -cnotmatch '^/usr/lib/wsl/drivers/nv[a-z0-9_]+\.inf_amd64_[a-f0-9]+/libcuda\.so\.1\.1$'){throw 'Expected one WSL NVIDIA driver'}
    $driver=$found[0].Trim().Replace('/libcuda.so.1.1','')
    '--device=/dev/dxg'
    '--env=LD_LIBRARY_PATH=/usr/lib/wsl/lib'
    foreach($file in @('/usr/lib/wsl/lib/nvidia-smi','/usr/lib/wsl/lib/libdxcore.so','/usr/lib/wsl/lib/libcuda.so.1','/usr/lib/wsl/lib/libnvidia-ml.so.1',"$driver/libcuda.so.1.1","$driver/libnvidia-ml.so.1","$driver/libnvdxgdmal.so.1","$driver/nvcubins.bin","$driver/libnvidia-ptxjitcompiler.so.1")){
        "--mount=type=bind,src=$file,target=$file,ro"
    }
}

function Invoke-MeshGuardedPod([string]$containerName,[string[]]$arguments,[int]$minimumRam,[int]$seconds,[scriptblock]$check) {
 if($containerName -notmatch '^mesh-k3d-[a-f0-9]{32}$'){throw 'Unexpected test container ID'}
 $p=[Diagnostics.Process]::new()
 $p.StartInfo.FileName=$pod
 $p.StartInfo.UseShellExecute=$false
 $p.StartInfo.CreateNoWindow=$true
 $p.StartInfo.RedirectStandardOutput=$true
 $p.StartInfo.RedirectStandardError=$true
 foreach ($arg in ($connection+$arguments)){$p.StartInfo.ArgumentList.Add($arg)}
 $timer=[Diagnostics.Stopwatch]::StartNew()
 $start=$false
 try{
    & $check
    if(!( $p.Start() )){throw 'Podman did not start'}
    $start=$true
    $stdout=$p.StandardOutput.ReadToEndAsync()
    $stderr=$p.StandardError.ReadToEndAsync()
    $prior=0
    while(!$p.WaitForExit(2500)){
       & $check
       if ($timer.Elapsed.TotalSeconds -ge $seconds){throw 'Stage time limit'}
       if ($timer.Elapsed.TotalSeconds -gt $prior){
        $s=Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,FreeVirtualMemory
        if([math]::Min($s.FreePhysicalMemory,$s.FreeVirtualMemory) -lt ($minimumRam*1MB)){throw "Host RAM reserve reached. $([math]::Floor($s.FreePhysicalMemory/1024)) MiB physical and $([math]::Floor($s.FreeVirtualMemory/1024)) MiB virtual free"}
        foreach ($v in 'C','F','G'){if((Get-PSDrive $v).Free -lt 10GB){throw 'Disk reserve reached'}}
        $prior=$timer.Elapsed.TotalSeconds+3
       }
    }
    $o=$stdout.GetAwaiter().GetResult(); $e=$stderr.GetAwaiter().GetResult()
    if($p.ExitCode -ne 0) {
       $lines=($o+" "+$e) -split '\r?\n'
       $lines|Where-Object {$_ -match 'fatal|error:|Error|Killed|cannot|denied|failed|not found'} | Select-Object -First 15 | ForEach-Object {$_.Substring(0,[math]::Min($_.Length,340))}
       $lines|Select-Object -Last 10|ForEach-Object {$_.Substring(0,[math]::Min($_.Length,295))}
       throw "Podman stage exit $($p.ExitCode)"
    }
    if ($e){($e -split '\r?\n')|Select-Object -Last 4 |ForEach-Object {$_.Substring(0,[math]::Min($_.Length,300))}}
    ($o -split '\r?\n')|Select-Object -Last 8 | ForEach-Object {$_.Substring(0,[math]::Min($_.Length,1100))}
    "Elapsed $([math]::Round($timer.Elapsed.TotalSeconds,1))s"
 }finally{
    if ($start -and !$p.HasExited) {
       & $pod @connection stop --time 3 $containerName
       $null=$p.WaitForExit(12000)
    }
    $p.Dispose()
 }
}

$runner=@('run','--rm','--pull=never','--http-proxy=false','--read-only','--cap-drop=all','--security-opt=no-new-privileges','--user=10001:10001','--ulimit=core=0','--pids-limit=256','--cpus=2','--network=none','--env=HOME=/tmp','--env=PYTHONDONTWRITEBYTECODE=1','--env=HF_HUB_OFFLINE=1','--env=HF_HUB_DISABLE_TELEMETRY=1','--env=HF_HUB_DISABLE_IMPLICIT_TOKEN=1','--env=TRANSFORMERS_OFFLINE=1','--env=CUDA_VISIBLE_DEVICES=0','--env=OMP_NUM_THREADS=1','--env=MKL_NUM_THREADS=1','--env=OPENBLAS_NUM_THREADS=1','--tmpfs=/tmp:rw,size=1600m,nodev,nosuid','--env=PYTHONPATH=/probe:/opt:/opt/lib:/opt/ops','--env=HF_HUB_DISABLE_XET=1','--timeout=3600')
$hostLimit=12
$assets=@('encoder')
$program='encoder.py'
$extra=@("--env=MESH_ENCODER_ATTENTION=$EncoderAttention")
$folders=@()
if ($CaptureRound -and ($Stage -ne 'geometry' -or $Part -ne 'reduction')){
    throw 'CaptureRound is only valid for the geometry reduction probe'
}
if($Stage -eq 'geometry'){
    if($Part -notin 'coarse','anchors','detail','decode','repair','reduction','caps' -or !$Ops){throw 'Geometry needs a geometry -Part and -Ops'}
    $hostLimit=if($Part -eq 'detail'){17}else{12}
    $program='geometry.py'
    $assets=@('geometry')
    $folders=switch ($Part) {
        coarse {'coarse_transformer';'coarse_scheduler'}
        anchors {'coarse_vae';'transformer'}
        detail {'transformer';'scheduler'}
        decode {'vae'}
        repair {'postprocessing_config.json'}
        reduction {'postprocessing_config.json'}
        caps {'postprocessing_config.json'}
    }
    if($FlowAttention -ne 'auto' -and $Part -notin 'coarse','detail','anchors','decode'){throw 'Kernel control applies to flow and VAE checks only'}
    $extra=@("--env=MESH_REDUCTION_CAPTURE=$CaptureRound","--env=MESH_FLOW_ATTENTION=$FlowAttention","--env=MESH_GEOMETRY_PART=$Part",'--env=TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib','--env=TRITON_CACHE_DIR=/tmp/triton','--env=FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE=0')
}
if($Stage -eq 'texture') {
    if($Part -notin 'unwrap','render','maps','bake'){throw 'Texture needs -Part unwrap, render, maps or bake'}
    if($RepairTrace -cnotmatch '^oracle-geometry-[0-9a-f]{32}$'){throw 'A repaired synthetic checkpoint is required'}
    $geometry=Join-Path $repo ".scratch\$RepairTrace"
    if ((Get-Item $geometry -Force).LinkType){throw 'Unexpected geometry link'}
    $last=Get-Content -LiteralPath (Join-Path $geometry 'progress.jsonl') -Tail 1|ConvertFrom-Json
    if($last.stage -cne 'complete' -or $last.part -cne 'repair' -or $last.policy -cne 'auto'){throw 'Expected completed geometry reference'}
    $mesh=Join-Path $geometry 'geometry.glb'
    if((Get-FileHash -LiteralPath $mesh).Hash -ine '5abc4576ea28253783261815dd03ac048cb2ca8cdcf56afd73f06ebeb1305f80'){throw 'Expected the qualified synthetic mesh'}
    $program='texture.py'
    $hostLimit=if($Part -eq 'maps'){18}else{12}
    $assets=if($Part -eq 'maps'){@('texture')}else{@()}
    if ($Part -ne 'maps' -and ($ResumeStep -or $ResumeTrace -or $FlowAttention -ne 'auto')){throw 'Use -Part maps for texture diffusion controls'}
    $extra=@("--env=MESH_TEXTURE_PART=$Part","--env=MESH_FLOW_ATTENTION=$FlowAttention",'--env=TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib','--env=TRITON_CACHE_DIR=/tmp/triton')
}
function Add-OracleInput([string]$member,[string]$leaf,[string[]]$keys) {
    if(!$leaf -or $leaf -cnotmatch '^oracle-(encoder|geometry|texture)-[0-9a-f]{32}$'){throw "Missing $member checkpoint directory name"}
    $kind=if($member -eq 'encoder'){'encoder'}elseif($member -in 'unwrap','render','maps'){'texture'}else{'geometry'}
    if(!$leaf.StartsWith("oracle-$kind-")){throw "Incorrect checkpoint type for $member"}
    $folder=Join-Path $repo ".scratch\$leaf"
    if ((Get-Item $folder -Force).LinkType){throw 'Unexpected checkpoint link'}
    $last=Get-Content -LiteralPath (Join-Path $folder 'progress.jsonl') -Tail 1|ConvertFrom-Json
    if ($last.PSObject.Properties.Name.Contains('policy') -and $last.policy -ne 'auto'){throw 'A matched-kernel diagnostic cannot replace the default reference'}
    if ($last.stage -cne 'complete' -or ($kind -ne 'encoder' -and $last.part -cne $member)){throw 'Preceding stage incomplete or mismatched'}
    foreach($key in $keys){
        if($key -ceq 'aligned.png'){
            $file=Join-Path $folder $key
            if((Get-Item $file -Force).Length -gt 2MB){throw 'Unexpected alignment image size'}
            Get-OracleBind $file "/prior/$member/$key"
            continue
        }
        foreach($suffix in 'bin','json'){
            $file=Join-Path $folder "$key.$suffix"
            $max=if($key -eq 'detail_faces' -and $suffix -eq 'bin'){320MB}elseif($suffix -eq 'json'){4KB}else{256MB}
            if((Get-Item $file -Force).Length -gt $max){throw 'Unexpected checkpoint size'}
            Get-OracleBind $file "/prior/$member/$key.$suffix"
        }
    }
}
$drives=@('C','F','G')
foreach ($v in $drives){if((Get-PSDrive $v).Free -lt 10GB){throw 'Insufficient free disk space'}}
& $activity
$null=Assert-OracleColdStart
$mounts=@(Get-OracleDrivers)
$mounts+=Get-OracleBind $package '/opt/kandinsky3d'
$mounts+=Get-OracleBind $Caddy '/input.png'
$mounts+=Get-OracleBind (Join-Path $probe 'common.py') '/probe/common.py'
$mounts+=Get-OracleBind (Join-Path $probe $program) '/probe/run.py'
if ($Stage -eq 'geometry'){
    foreach ($lib in 'libmesh','libsparse','librope','librepair_ops'){
        $file="$lib.cpython-312-x86_64-linux-gnu.so"
        $mounts+=Get-OracleBind (Join-Path $Ops $file) "/opt/ops/$file"
    }
    if ($Part -in 'anchors','decode'){
        if(!$Flex -or (Get-Item -LiteralPath $Flex -Force).LinkType -or (Get-ChildItem -LiteralPath $Flex -Force -Recurse|Where-Object LinkType)){throw 'Supply the verified rootless FlexGEMM package'}
        $mounts+=Get-OracleBind (Join-Path $Flex 'flex_gemm') '/opt/ops/flex_gemm'
    }
    if ($Part -in 'coarse','detail'){
        $mounts+=@(Add-OracleInput 'encoder' $EncoderTrace @("${Part}_features","${Part}_cls","${Part}_positions"))
    }
    if($ResumeStep -or $ResumeTrace){
        $depth=if($Part -eq 'detail'){30}else{50}
        if($Part -notin 'coarse','detail' -or $FlowAttention -ne 'efficient' -or $ResumeStep -lt 1 -or $ResumeStep -ge $depth -or $ResumeTrace -cnotmatch '^oracle-geometry-[0-9a-f]{32}$'){throw 'Invalid diagnostic restart'}
        $folder=Join-Path $repo ".scratch\$ResumeTrace"
        if((Get-Item $folder -Force).LinkType){throw 'Unexpected diagnostic link'}
        $log=Join-Path $folder 'progress.jsonl'
        if((Get-Item $log -Force).LinkType -or (Get-Item $log).Length -gt 1MB){throw 'Invalid diagnostic log'}
        $events=@(Get-Content -LiteralPath $log|ForEach-Object {$_|ConvertFrom-Json})
        if(!($events|Where-Object {$_.stage -ceq 'geometry' -and $_.part -ceq $Part -and $_.seed -eq 42}) -or !($events|Where-Object {$_.stage -ceq 'attention' -and $_.policy -ceq 'efficient'})){throw 'Expected synthetic same-kernel trace'}
        $key="${Part}_step$ResumeStep"
        foreach($suffix in 'json','bin'){
            $file=Join-Path $folder "$key.$suffix"
            $max=if($suffix -eq 'bin'){16MB}else{4KB}
            if((Get-Item $file -Force).Length -gt $max){throw 'Excessive diagnostic checkpoint'}
            $mounts+=Get-OracleBind $file "/prior/restart/$key.$suffix"
        }
        $extra+="--env=MESH_FROM_STEP=$ResumeStep"
    }
    if ($Part -eq 'anchors'){$mounts+=@(Add-OracleInput 'coarse' $CoarseTrace @('coarse_latents'))}
    if ($Part -in 'detail','decode'){$mounts+=@(Add-OracleInput 'anchors' $AnchorTrace @('anchors'))}
    if ($Part -eq 'decode'){$mounts+=@(Add-OracleInput 'detail' $DetailTrace @('detail_latents'))}
    if ($Part -in 'repair','reduction'){$mounts+=@(Add-OracleInput 'decode' $DecodeTrace @('detail_vertices','detail_faces'))}
}
if ($Stage -eq 'texture'){
    $mounts+=Get-OracleBind $mesh '/geometry.glb'
    if($Part -in 'render','bake'){$mounts+=@(Add-OracleInput 'unwrap' $UvTrace @('points','faces','uv'))}
    if($Part -eq 'maps'){
        $mounts+=@(Add-OracleInput 'render' $RenderTrace @('aligned.png','normal','position'))
        if($ResumeStep -or $ResumeTrace){
            if($ResumeStep -lt 1 -or $ResumeStep -ge 20 -or $ResumeTrace -cnotmatch '^oracle-texture-[a-f0-9]{32}$'){throw 'Invalid texture restart'}
            $folder=Join-Path $repo ".scratch\$ResumeTrace"
            if((Get-Item $folder -Force).LinkType){throw 'Unexpected restart link'}
            $log=Join-Path $folder 'progress.jsonl'
            if((Get-Item $log -Force).LinkType -or (Get-Item $log).Length -gt 1MB){throw 'Invalid texture log'}
            $events=@(Get-Content -LiteralPath $log|ForEach-Object {$_|ConvertFrom-Json})
            $begin=@($events|Where-Object {$_.stage -ceq 'texture_load' -and $_.policy -ceq $FlowAttention -and $_.conditions -cmatch '^[0-9a-f]{64}$'})
            if($begin.Count -ne 1 -or !($events|Where-Object {$_.stage -ceq 'texture' -and $_.part -ceq 'maps' -and $_.seed -eq 42}) -or !($events|Where-Object {$_.stage -ceq 'texture_step' -and $_.step -eq $ResumeStep})){throw 'Mismatched texture trajectory'}
            foreach($suffix in 'json','bin'){
                $file=Join-Path $folder "maps_step$ResumeStep.$suffix"
                $max=if($suffix -eq 'bin'){3MB}else{4KB}
                if((Get-Item $file -Force).Length -gt $max){throw 'Excessive texture checkpoint'}
                $mounts+=Get-OracleBind $file "/prior/restart/maps_step$ResumeStep.$suffix"
            }
            $extra+="--env=MESH_FROM_STEP=$ResumeStep"
            $extra+="--env=MESH_CONDITIONS=$($begin[0].conditions)"
        }
    }
    if($Part -eq 'bake'){
        $mounts+=@(Add-OracleInput 'render' $RenderTrace @('position','depth','cosine','world_to_camera'))
        $mounts+=@(Add-OracleInput 'maps' $MapTrace @('albedo','material'))
    }
}
$files=Get-Content -LiteralPath (Join-Path $repo 'reference\kandinsky\artifacts.json') -Raw|ConvertFrom-Json
foreach($file in $files){
    if(!$assets -or $file.group -notin $assets){continue}
    if ($Stage -eq 'geometry' -and ($file.name.Split('/')[0] -notin $folders -or ($Part -eq 'anchors' -and $file.name -like 'transformer/*.safetensors'))){continue}
    if ($file.name -eq 'LICENSE.md' -or $file.name -eq 'LICENSE' -or $file.name -eq 'NOTICE'){continue}
    if($file.name -notmatch '^[a-zA-Z0-9_./-]+\.(json|safetensors)$' -or $file.name.Contains('..')){throw 'Unexpected asset path'}
    $relative="$($file.group)/$($file.name)"
    $path=Join-Path $Cache $relative
    if((Get-Item -LiteralPath $path -Force).Length -ne $file.size -or (Get-FileHash -LiteralPath $path).Hash -ine $file.sha256){throw "Wrong pinned asset $relative"}
    $mounts+=Get-OracleBind $path "/weights/$relative"
    & $activity
}
$id=[Guid]::NewGuid().ToString('N')
$name="mesh-k3d-$id"
$scratch=Join-Path $repo '.scratch'
if((Get-Item -LiteralPath $scratch -Force).LinkType){throw 'Unexpected scratch link'}
$out=Join-Path $scratch "oracle-$Stage-$id"
$gate=[Threading.Mutex]::new($false,'Local\TeamyInferenceBenchmarkGpu0')
$taken=$false
try {
    try{$taken=$gate.WaitOne(0)}catch [Threading.AbandonedMutexException]{$taken=$true;throw 'Previous GPU owner exited unexpectedly. Recheck before launching.'}
    if(!$taken){throw 'GPU lease busy'}
    foreach($sampleIndex in 1..3){
        if($sampleIndex -gt 1){Start-Sleep -Seconds 1}
        $sample=Assert-OracleColdStart
    }
    $null=New-Item -ItemType Directory -Path $out -ErrorAction Stop
    $mounts+=Get-OracleBind $out '/out' -Writable
    $limit=$sample.allocator_ceiling_mib
    $pending=$sample.pending_mib
    $floor=$pending+$sample.safety_mib
    # Let the Linux VM evict earlier file-backed pages while uploading the
    # large detail checkpoint. Keep the original cold host/RAM guard.
    $containerLimit=if($Stage -eq 'geometry' -and $Part -eq 'detail'){6}else{$hostLimit}
    $launch=@("--name=$name","--memory=$($containerLimit)g","--memory-swap=$($containerLimit)g","--env=MESH_LIMIT_MIB=$limit","--env=MESH_FLOOR_MIB=$floor",'--entrypoint=python',$ImageId,'-B','-u','/probe/run.py')
    "Oracle path $out"
    "Cold admission $($sample.board_free_mib) MiB free, $($sample.required_free_mib) MiB required, reserve $floor MiB"
    $observed=@{First=$true;Low=$sample.board_free_mib}
    Invoke-MeshGuardedPod $name ($runner+$mounts+$extra+$launch) 6 3600 {
        $reading=if($observed.First){Assert-OracleColdStart}else{Get-OracleBoard}
        $observed.First=$false
        # After admission only WSL may represent this container's own CUDA work.
        if($reading.blocker -and $reading.blocker -cne 'wsl'){throw "GPU activity ($($reading.blocker)). Releasing this isolated stage."}
        $observed.Low=[Math]::Min([long]$observed.Low,[long]$reading.board_free_mib)
        if($reading.pending_mib -gt $pending -or $reading.board_free_mib -lt $floor){throw 'GPU reservation changed. Releasing the isolated stage.'}
    }
    "Minimum sampled free VRAM $($observed.Low) MiB"
} finally {
    if($taken){$gate.ReleaseMutex()}
    $gate.Dispose()
}
