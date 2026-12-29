#Requires -Version 7.4
# Offline, fixed synthetic probes only. The host never interprets Python.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('condition','structure','flow','sparse','schedule','interpolation','operators','decoder_layers_fixture','postprocess','midpoint','partition','pec')][string]$Probe,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [Parameter(Mandatory)][string]$Root,
    [Parameter(Mandatory)][string]$Folder,
    [string]$EncodingReceipt,
    [ValidateSet('structure','shape512','shape1024','texture')][string]$Stage='structure',
    [string]$Fixture,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$CaddyRun,
    [ValidateSet('fixture','cascade','detail')][string]$Decoders='fixture',
    [switch]$Trajectory,
    [ValidateRange(0,12)][int]$Through=0,
    [switch]$TraceOnly
)
$ErrorActionPreference = 'Stop'
if ($TraceOnly -and $Probe -ne 'condition') { throw 'TraceOnly applies to conditioning only' }
if ($Decoders -ne 'fixture' -and ($Probe -ne 'sparse' -or !$CaddyRun -or $Stage -ne 'structure')) {
    throw 'A caddy decoder pass requires a named synthetic worker run'
}
$Stage=$Stage.ToLowerInvariant()
if (($Trajectory -and (!$CaddyRun -or $Probe -ne 'flow')) -or ($Through -and !$Trajectory)) {
    throw 'A schedule requires a named synthetic flow run'
}
$caddyFlow=$Probe -eq 'flow' -and ($Stage -ne 'structure' -or $Trajectory)
$caddyDecoder=($Probe -eq 'sparse' -and $Decoders -ne 'fixture') -or ($Probe -eq 'structure' -and $Stage -eq 'structure')
if ($CaddyRun -and ((!$caddyFlow -and !$caddyDecoder) -or $Fixture -or $EncodingReceipt)) {
    throw 'The caddy replay accepts only named synthetic flow or decoder stages'
}
$Folder = (Resolve-Path -LiteralPath $Folder).Path
$packet = Join-Path $Folder $(if ($TraceOnly) { 'trace.json' } else { 'reference.bin' })
if (Test-Path -LiteralPath $packet) { throw 'Probe destination exists' }

function Get-MeshReadOnlyMount([string]$Path, [string]$Target) {
    if ((Get-Item -LiteralPath $Path).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Expected a regular file, no reparse point' }
    if ($Path -notmatch '^[A-Za-z]:\\' -or $Path -match '[,"\r\n]') { throw 'Expected an individual local drive file' }
    $volume = $Path.Substring(0,1).ToLowerInvariant()
    $relative = $Path.Substring(3).Replace('\','/')
    return "--mount=type=bind,src=/mnt/$volume/$relative,target=$Target,ro"
}

function Get-MeshCaddyMount([string]$Source,[string]$Digest,[long]$Bytes,[string]$Target) {
    if ($Digest -notmatch '^[0-9a-f]{64}$') { throw 'Missing pinned caddy hash' }
    $item=Get-Item -LiteralPath $Source
    if ($item.PSIsContainer -or $item.LinkType -or $item.Length -ne $Bytes -or
        (Get-FileHash -LiteralPath $item.FullName).Hash -ne $Digest) {
        throw "Unrecognized synthetic data for $Target"
    }
    Get-MeshReadOnlyMount $item.FullName $Target
}

function Get-MeshCaddyMounts {
    $manifest=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json')).Path
    $case=Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
    $data=Join-Path $PSScriptRoot "../.scratch/native-worker-$CaddyRun/probes"
    if ($Probe -eq 'structure') {
        Get-MeshReadOnlyMount $manifest '/opt/caddy.json'
        Get-MeshCaddyMount (Join-Path $data 'flow-Structure/step-12.f32') $case.structure 524288 '/opt/structure.f32'
        return
    }
    if ($Probe -eq 'sparse') {
        Get-MeshReadOnlyMount $manifest '/opt/caddy.json'
        if ($Decoders -eq 'cascade') {
            Get-MeshCaddyMount (Join-Path $data 'occupancy-32.u8') $case.grid32.sha256 32768 '/opt/mask-32.u8'
            Get-MeshCaddyMount (Join-Path $data 'flow-Shape512/step-04.f32') $case.coarse ($case.grid32.count*128) '/opt/coarse.f32'
        } else {
            Get-MeshCaddyMount (Join-Path $data 'decode-Cascade/occupancy-64.u8') $case.grid64.sha256 262144 '/opt/mask-64.u8'
            Get-MeshCaddyMount (Join-Path $data 'flow-Shape1024/step-04.f32') $case.shape ($case.grid64.count*128) '/opt/shape.f32'
            Get-MeshCaddyMount (Join-Path $data 'flow-Texture/step-12.f32') $case.texture ($case.grid64.count*128) '/opt/texture.f32'
        }
        return
    }
    if ($Stage -eq 'structure') {
        Get-MeshReadOnlyMount $manifest '/opt/caddy.json'
        Get-MeshCaddyMount (Join-Path $data 'conditioning-512.f32') $case.conditioning512 (1029*1024*4) '/opt/conditioning.f32'
        return
    }
    $coarse=$Stage -eq 'shape512'
    $side=if ($coarse){ 512 }else{ 1024 }
    $grid=if ($coarse){ $case.grid32 }else{ $case.grid64 }
    $mask=if ($coarse){ 'occupancy-32.u8' }else{ 'decode-Cascade/occupancy-64.u8' }
    $features=if ($coarse){ $case.conditioning512 }else{ $case.conditioning1024 }
    if (!$grid -or $grid.count -le 0 -or $grid.count -gt 32768) { throw 'Missing pinned caddy grid' }
    $edge=$side/16
    Get-MeshReadOnlyMount $manifest '/opt/caddy.json'
    Get-MeshCaddyMount (Join-Path $data "conditioning-$side.f32") $features (($edge*$edge+5)*1024*4) '/opt/conditioning.f32'
    Get-MeshCaddyMount (Join-Path $data $mask) $grid.sha256 ($edge*$edge*$edge) '/opt/mask.u8'
    if($Stage -eq 'texture'){
        Get-MeshCaddyMount (Join-Path $data 'flow-Shape1024/step-04.f32') $case.shape ($grid.count*32*4) '/opt/shape.f32'
    }
}

function Invoke-MeshCpuReference {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $chainReader=Join-Path $PSScriptRoot 'Read-MeshFlowChain.ps1'
    $options=@()
    $throughStep=$Through
    $timeout=if ($Probe -in 'schedule','interpolation','operators','decoder_layers_fixture','postprocess','midpoint','partition','pec') {150} else {2400}
    if ($Trajectory) {
        $chain=& $chainReader -Stage $Stage -Folder $Folder
        if (!$throughStep) { $throughStep=$chain.Total }
        if ($throughStep -lt $chain.Count -or $throughStep -gt $chain.Total) {throw 'Invalid resume range'}
        if ($throughStep -eq $chain.Count) {return}
        $options+=@('--env=MESH_TRAJECTORY=1',"--env=MESH_THROUGH=$throughStep","--env=MESH_AFTER=$($chain.Count)")
        $scriptPath=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../reference/trajectory.py')).Path
        $options+=@(Get-MeshReadOnlyMount $scriptPath '/opt/mesh_trajectory.py')
        if ($chain.Count -gt 0) {
            $latest=Join-Path $Folder ('step-{0:d2}.bin' -f $chain.Count)
            $digest=(Get-FileHash -LiteralPath $latest -Algorithm SHA256).Hash.ToLowerInvariant()
            $options+="--env=MESH_PREVIOUS=$digest"
            $options+=@(Get-MeshReadOnlyMount $latest '/opt/previous.bin')
        }
        # Limit an entire sequence independently of the per-step checkpoints.
        $timeout=28800
    }
    $connection = @('--connection', $ReferenceMachine)
    $machines = & podman machine list --format=json | ConvertFrom-Json
    if ($LASTEXITCODE -or @($machines | Where-Object { $_.Name -ceq $ReferenceMachine -and $_.Running }).Count -ne 1) {
        throw 'Select an already running WSL machine. No VM is started by this test.'
    }
    $rootless = & podman @connection info --format '{{.Host.Security.Rootless}}'
    if ($LASTEXITCODE -or $rootless -cne 'true') { throw 'Requires a rootless Podman connection' }
    $image = 'f9bcc7bf7b9bf2e6bfadb650b39e89d2e4fb3845ae041bd203dadfc598452c0f'
    & podman @connection image exists $image
    if ($LASTEXITCODE) { throw 'Requires the existing qualified offline image' }
    $name = "teamy-mesh-$Probe-" + [guid]::NewGuid().ToString('N')
    if ($Stage -ne 'structure' -and ($Probe -ne 'flow' -or (!$Fixture -and !$CaddyRun))) {throw 'A sparse flow needs a fixture folder'}
    $sourceName = if ($Stage -ne 'structure') { 'sparse_flow' } else { $Probe }
    $program = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot "../reference/$sourceName.py")
    if ($Probe -eq 'operators') {
        $helper=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/structure_operators.py')
        $decoding=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/decoder_observation.py')
        $program=$decoding+[char]10+$helper+[char]10+$program
    }
    if ($Probe -in 'midpoint','pec') {
        $fixture=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/torus.py') -Raw
        $program=$fixture+[char]10+$program
    }
    if ($Probe -eq 'partition') {
        $hook=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/solid_observation.py') -Raw
        $program=$hook+[char]10+$program
    }
    if ($Probe -eq 'postprocess') {
        $hook=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/contour_observation.py') -Raw
        $program=$hook+[char]10+$program
    }
    if ($Probe -eq 'decoder_layers_fixture') {
        $layers=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/decoder_layers.py')
        $framing=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy_trace.py')
        $program=$layers+[char]10+$framing+[char]10+$program
    }
    $mapping = switch ($Probe) {
        'decoder_layers_fixture' { @{} }
        'operators' { @{} }
        'postprocess' { @{} }
        'midpoint' { @{} }
        'partition' { @{} }
        'pec' { @{} }
        'schedule' { @{} }
        'interpolation' { @{} }
        'condition' { @{ 'licensed-dino/model.safetensors'='/weights/dino.safetensors'; 'caddy-input/input.png'='/opt/input.png' } }
        'structure' { @{ 'weights/shape.safetensors'='/weights/shape.safetensors' } }
        'sparse' { @{ 'weights/shape.safetensors'='/weights/shape.safetensors'; 'weights/texture.safetensors'='/weights/texture.safetensors' } }
        'flow' { @{ 'weights/turbo.safetensors'='/weights/turbo.safetensors' } }
    }
    if ($Decoders -eq 'cascade') { $mapping.Remove('weights/texture.safetensors') }
    $mounts = foreach ($path in $mapping.Keys) {
        $file = Get-Item -LiteralPath (Join-Path $Root $path)
        if ($file.PSIsContainer) { throw 'Expected a single input file' }
        if ($Probe -eq 'condition' -and $path -eq 'caddy-input/input.png' -and
            (Get-FileHash -LiteralPath $file.FullName).Hash -ne '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9') {
            throw 'Expected the archived synthetic tea caddy'
        }
        Get-MeshReadOnlyMount $file.FullName $mapping[$path]
    }
    if ($CaddyRun) {
        $mounts=@($mounts)+@(Get-MeshCaddyMounts)
    } elseif ($Probe -eq 'flow') {
        $record = Get-Content -LiteralPath $EncodingReceipt -Raw | ConvertFrom-Json -Depth 30
        $side = if ($Stage -in @('structure','shape512')) {512} else {1024}
        $features = @($record.sequences | Where-Object { $_.preparation.resolution -eq $side })
        if ($features.Count -ne 1 -or $features[0].preparation.source_sha256 -ne '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9') { throw 'Expected a synthetic caddy receipt' }
        $file = Get-Item -LiteralPath $features[0].output
        if ($file.Length -ne ((($side/16)*($side/16)+5)*1024*4) -or (Get-FileHash -LiteralPath $file.FullName).Hash -ne $features[0].sha256) { throw 'Invalid caddy tokens' }
        $mounts = @($mounts) + @(Get-MeshReadOnlyMount $file.FullName '/opt/conditioning.f32')
        if ($Stage -ne 'structure') {
            $mask=Get-Item -LiteralPath (Join-Path $Fixture "mask-$($side/16).u8")
            $expected=if($side -eq 512){'3b948a5734e4e985405d8ea6e772541f22734500ecc6069a3dd85e353cc3f9a3'}else{'cf6451ea71357f7c97f975029cedd163f057f4e9370c61d74c0b0072a5eb1267'}
            if((Get-FileHash -LiteralPath $mask.FullName).Hash -ne $expected){throw 'Use the 44-cell synthetic fixture'}
            $mounts += @(Get-MeshReadOnlyMount $mask.FullName '/opt/mask.u8')
            if($Stage -eq 'texture'){
                $shape=Get-Item -LiteralPath (Join-Path $Fixture 'shape.f32')
                if((Get-FileHash -LiteralPath $shape.FullName).Hash -ne 'd4f77a136a4e79942efb188b64b56e4f6cad119655c852c95c9426f6f1c412e4'){throw 'Expected the synthetic shape'}
                $mounts += @(Get-MeshReadOnlyMount $shape.FullName '/opt/shape.f32')
            }
        }
    }
    $processors = if ($Probe -in 'operators','decoder_layers_fixture','postprocess','midpoint','partition','pec') { '0.5' } else { '1' }
    $budget = if ($Probe -in 'operators','decoder_layers_fixture','postprocess','midpoint','partition','pec') { '2g' } elseif ($Probe -in @('flow','sparse')) { '12g' } elseif ($Probe -in 'schedule','interpolation') { '4g' } else { '8g' }
    $arguments = @(
        'run', '--rm', '--pull=never', '--network=none', '--http-proxy=false',
        '--read-only', '--cap-drop=all', '--security-opt=no-new-privileges',
        '--user=10001:10001', '--ulimit=core=0', '--pids-limit=128',
        "--timeout=$timeout", "--cpus=$processors", "--memory=$budget", "--memory-swap=$budget", "--name=$name",
        "--env=MESH_DECODERS=$Decoders", "--env=MESH_CADDY=$([int][bool]$CaddyRun)", "--env=MESH_FLOW=$Stage", "--env=MESH_TRACE=$([int][bool]$TraceOnly)", '--env=CUDA_VISIBLE_DEVICES=-1', '--env=OMP_NUM_THREADS=1', '--env=MKL_NUM_THREADS=1'
    ) + $options + @($mounts) + @('--entrypoint=python', $image, '-u', '-c', $program)
    $temporary = Join-Path $Folder ("." + [guid]::NewGuid().ToString("N") + ".partial")
    $start=[Diagnostics.ProcessStartInfo]::new()
    $start.FileName=(Get-Command podman -CommandType Application | Select-Object -First 1).Source
    $start.UseShellExecute=$false
    $start.CreateNoWindow=$true
    $start.RedirectStandardOutput=$true
    $start.RedirectStandardInput=$true
    foreach ($argument in @($connection)+@($arguments)) { $start.ArgumentList.Add($argument) }
    $process=$null
    $transfer=$null
    $complete=$false
    $sink=[IO.FileStream]::new($temporary,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read,1)
    try {
        # Keep stdout binary and watch the actual process throughout the pass.
        # The random name is the only container this invocation may release.
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        $process=[Diagnostics.Process]::Start($start)
        $process.StandardInput.Close()
        $transfer=$process.StandardOutput.BaseStream.CopyToAsync($sink)
        while (!$process.WaitForExit(3000)) {
            & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
            & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $Folder
            if ($transfer.IsFaulted) { $transfer.GetAwaiter().GetResult() }
            if ($Trajectory -and $sink.Position -gt $chain.Offset) {
                $chain=& $chainReader -Stage $Stage -Folder $Folder -Staging $temporary -Offset $chain.Offset
            }
            if ($sink.Position -gt 512MB) { throw 'Reference packet exceeds the transfer budget' }
        }
        $null=$transfer.GetAwaiter().GetResult()
        if ($sink.Position -gt 512MB) {throw 'Oversized reference output'}
        $sink.Dispose()
        if ($Trajectory) {
            $chain=& $chainReader -Stage $Stage -Folder $Folder -Staging $temporary -Offset $chain.Offset -Finished
        }
        if ($process.ExitCode) { throw "Reference container exited $($process.ExitCode)" }
        if ($Trajectory) {
            if ($chain.Count -ne $throughStep) {throw 'Missing reference steps'}
        } else {
            [IO.File]::Move($temporary, $packet, $false)
        }
        $complete=$true
    } finally {
        if ($process -and !$complete) {
            & podman @connection stop --ignore --time 2 $name | Out-Null
            if ($LASTEXITCODE -or !$process.WaitForExit(12000)) { Write-Warning "Could not confirm stop of $name" }
        }
        if ($process) { $process.Dispose() }
        $sink.Dispose()
        if (($Trajectory -or !$complete) -and (Test-Path -LiteralPath $temporary)) { Remove-Item -LiteralPath $temporary -ErrorAction Continue }
    }
}

Invoke-MeshCpuReference
