#Requires -Version 7.4
# Run in a dedicated shell. No GPU is contacted with -CheckOnly.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [ValidateSet('structure','shape512','shape1024','texture')][string[]]$Stages=@('structure'),
    [ValidateRange(0,12)][int]$Through=1,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ReferenceRun,
    [switch]$CheckOnly,
    [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$plans=& $mesh --output-format json model schedule --variant turbo --seed 42|ConvertFrom-Json -Depth 20
if($LASTEXITCODE -or $plans.Count -ne 4){throw 'Missing schedule'}
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$inputFolder=(Resolve-Path -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun/probes")).Path
$destination=Join-Path $scratch "cuda-flow-$Run"
$fixture=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json')|ConvertFrom-Json
$weights=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json')|ConvertFrom-Json
$failures=[Collections.Generic.List[string]]::new()

function Test-MeshFloatFile([string]$Path,[string]$Hash,[long]$Size) {
    $file=Get-Item -LiteralPath $Path
    if ($file.LinkType -or $file.Length -ne $Size -or (Get-FileHash -LiteralPath $Path).Hash -ne $Hash) {
        throw "Unexpected synthetic input or damaged tensor $($file.Name)"
    }
}

function Get-MeshCheckedStep([string]$Folder,[int]$Number,[bool]$OnDevice) {
    $path=Join-Path $Folder ('step-{0:d2}.json' -f $Number)
    $meta=Get-Content -LiteralPath $path -Raw |ConvertFrom-Json
    $hasCuda=$meta.PSObject.Properties.Name -contains 'cuda' -and $meta.cuda
    if ($meta.variant -ne 'turbo' -or $meta.precision -ne 'f32' -or $meta.format -ne (1+[int]$OnDevice) -or $hasCuda -ne $OnDevice -or
        $meta.stage -ne $stage -or $meta.seed -ne $plan.seed -or $meta.completed -ne $Number -or $meta.tokens -ne $count -or
        $meta.weights_sha256 -ne $weights.turbo.sha256 -or $meta.conditioning_sha256 -ne $features -or
        $meta.occupancy_sha256 -ne $gridHash -or $meta.shape_sha256 -ne $shapeHash) {
        throw "Unexpected metadata for $stage step $Number"
    }
    $data=[IO.Path]::ChangeExtension($path,'f32')
    Test-MeshFloatFile $data $meta.latent_sha256 ($count*128)
    [IO.FileInfo]$data
}

function Confirm-MeshFlowReceipts([int]$ThroughStep) {
    $covered=[Collections.Generic.HashSet[int]]::new()
    foreach($item in Get-ChildItem -LiteralPath $destination -Filter "$stage-*.json" -File) {
        if ($item.LinkType -or $item.Length -gt 4MB -or $item.Name -cnotmatch "^$stage-([0-9]+)-([0-9]+)\.json$") {
            throw "Unexpected pass receipt $($item.Name)"
        }
        $begin=[int]$Matches[1]
        $end=[int]$Matches[2]
        if ($begin -lt 1 -or $end -gt $plan.steps.Count -or $end -lt $begin){throw "Invalid range in $($item.Name)"}
        if ($begin -gt $ThroughStep){continue}
        $record=Get-Content -Raw -LiteralPath $item.FullName|ConvertFrom-Json -Depth 64
        $r=$record.Receipt
        $device=$r.gpu_stage
        & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device
        $path=Join-Path $out ('step-{0:d2}.json' -f $end)
        $step=Get-Content -Raw -LiteralPath $path|ConvertFrom-Json
        if ($record.Seconds -le 0 -or !$record.Admission.eligible -or $record.Admission.safety_mib -lt 2048 -or
            $record.Admission.free_mib -lt $record.Admission.required_free_mib -or $r.resumed_after -ne ($begin-1) -or
            $r.complete -ne ($end -eq $plan.steps.Count) -or $r.weights.verified_sha256 -ne $weights.turbo.sha256 -or
            $r.checkpoint.latent_sha256 -ne $step.latent_sha256 -or $r.checkpoint.completed -ne $end -or !$r.checkpoint.cuda -or
            $device.stage -ne $stage -or $device.peak_reserved_bytes -le 0 -or $device.peak_reserved_bytes -gt 12GB -or
            $device.peak_allocated_bytes -le 0 -or $device.peak_allocated_bytes -gt $device.peak_reserved_bytes -or
            $device.incremental_reserved_bytes -ne $device.peak_reserved_bytes -or
            ($r.schedule|ConvertTo-Json -Depth 20 -Compress) -cne ($plan|ConvertTo-Json -Depth 20 -Compress)) {
            throw "Inconsistent CUDA receipt $($item.Name)"
        }
        for ($i=$begin;$i -le $end;$i++){
            if(!$covered.Add($i)){throw "Overlapping pass receipts for $stage step $i"}
        }
        Write-Host ("{0} steps {1}-{2} · {3:n2}s · peak {4:n1} MiB reserved" -f $stage,$begin,$end,$record.Seconds,($device.peak_reserved_bytes/1MB))
    }
    for ($i=1;$i -le $ThroughStep;$i++) {
        if (!$covered.Contains($i)) {$failures.Add("Missing completed pass receipt at $stage step $i")}
    }
}

function Compare-MeshCpuStep([int]$Number) {
    $cpu=Get-MeshCheckedStep $cpuFolder $Number $false
    $cuda=Get-MeshCheckedStep $out $Number $true
    $a=[IO.File]::ReadAllBytes($cpu.FullName)
    $b=[IO.File]::ReadAllBytes($cuda.FullName)
    $n=$count*32
    $active=if($stage -eq 'structure'){$count*8}else{$n}
    $peak=0.0
    $ss=0.0
    $signal=0.0
    for($i=0;$i -lt $n;$i++) {
        $d=[double][BitConverter]::ToSingle($a,4*$i)-[double][BitConverter]::ToSingle($b,4*$i)
        if(![double]::IsFinite($d)){throw 'Nonfinite tensor'}
        $peak=[Math]::Max([Math]::Abs($d),$peak)
        $ss+=$d*$d
        if ($i -lt $active) {$signal+=$d*$d}
    }
    $rms=[Math]::Sqrt($ss/$n)
    $activeRms=[Math]::Sqrt($signal/$active)
    [pscustomobject]@{
        Stage=$stage;Step=$Number;Count=$n;RMSE=$rms;ActiveRMSE=$activeRms;Peak=$peak
        Cpu=(Get-FileHash -LiteralPath $cpu.FullName).Hash
        Cuda=(Get-FileHash -LiteralPath $cuda.FullName).Hash
        Passed=($rms -le 0.00002 -and $activeRms -le 0.00002 -and $peak -le 0.0005)
    }
}

function Write-MeshCudaReport($row,[string]$Path) {
    if (!$row) {throw "Missing comparison at $Path"}
    if (!$row.Passed) {$failures.Add($Path)}
    $text=$row|ConvertTo-Json -Depth 12
    if(Test-Path -LiteralPath $Path) {
        if((Get-Content -Raw -LiteralPath $Path).TrimEnd() -cne $text.TrimEnd()){throw "Different comparison at $Path"}
    } else {
        $text | Set-Content -LiteralPath $Path -Encoding utf8NoBOM
    }
    $row
}

if ($CheckOnly -or $Resume) {
    $item=Get-Item -LiteralPath $destination
    if (!$item.PSIsContainer -or $item.LinkType){throw 'Expected a private CUDA output directory'}
} else {
    $null=New-Item -ItemType Directory -Path $destination
}
if (!$CheckOnly) {
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda
}
Write-Host "CUDA comparison $Run"
foreach ($selected in $Stages) {
    $stage=$selected.ToLowerInvariant()
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    $plan=$plans|Where-Object {$_.stage -eq $stage}
    $wanted=if ($Through){$Through}else{$plan.steps.Count}
    if($wanted -gt $plan.steps.Count){throw "Invalid step for $stage"}
    $out=Join-Path $destination $stage
    $cpuFolder=Join-Path $inputFolder "flow-$stage"
    $side=if($stage -in 'structure','shape512'){512}else{1024}
    $features=$fixture."conditioning$side"
    $count=if($stage -eq 'structure'){4096}elseif($side -eq 512){$fixture.grid32.count}else{$fixture.grid64.count}
    $gridHash=if($stage -eq 'shape512'){$fixture.grid32.sha256}elseif($stage -ne 'structure'){$fixture.grid64.sha256}
    $shapeHash=if($stage -eq 'texture'){$fixture.shape}
    $tokens=Join-Path $inputFolder "conditioning-$side.f32"
    Test-MeshFloatFile $tokens $features ((($side/16)*($side/16)+5)*4096)
    $options=@('--stage',$stage,'--variant','turbo','--precision','f32','--seed','42','--conditioning',$tokens,'--output',$out,'--until',"$wanted",'--cuda')
    if ($stage -ne 'structure') {
        $path=if($side -eq 512){'occupancy-32.u8'}else{'decode-Cascade/occupancy-64.u8'}
        $mask=Join-Path $inputFolder $path
        Test-MeshFloatFile $mask $gridHash ([Math]::Pow(($side/16),3))
        $options+=@('--occupancy',$mask)
    }
    if ($shapeHash) {
        $shape=Join-Path $inputFolder 'flow-Shape1024/step-04.f32'
        Test-MeshFloatFile $shape $shapeHash ($count*128)
        $options+=@('--shape',$shape)
    }
    $previous=0
    if(Test-Path -LiteralPath $out) {
        if (!($CheckOnly -or $Resume) -or (Get-Item -LiteralPath $out).LinkType) {throw 'Choose a fresh CUDA stage directory'}
        $previous=@(Get-ChildItem -LiteralPath $out -File | Where-Object {$_.Name -cmatch '^step-[0-9]{2}\.json$'}).Count
        for ($i=1;$i -le $previous;$i++) {$null=Get-MeshCheckedStep $out $i $true}
        if ($previous -gt 0) {$options+=@('--resume',(Join-Path $out ('step-{0:d2}.json' -f $previous)))}
    }
    for ($i=1;$i -le $wanted;$i++) {$null=Get-MeshCheckedStep $cpuFolder $i $false}
    if ($previous -lt $wanted) {
        if ($CheckOnly) {throw "Missing GPU steps for $stage"}
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB of host RAM'}
        $admission=& $mesh --output-format json model admission --variant turbo --exporter hybrid|ConvertFrom-Json
        if($LASTEXITCODE -or !$admission.eligible -or $admission.required_free_mib -lt 20294) {
            throw "Full Turbo budget unavailable. $($admission.reason)"
        }
        $prefix=Join-Path $destination "$stage-$($previous+1)-$wanted"
        if (Test-Path -LiteralPath "$prefix.json"){throw 'Receipt exists'}
        $watch=[Diagnostics.Stopwatch]::StartNew()
        $raw=& $native --output-format json model sample @options
        $watch.Stop()
        if ($LASTEXITCODE){throw "CUDA $stage failed with $LASTEXITCODE"}
        $receipt=$raw|ConvertFrom-Json -Depth 64
        if (!$receipt.checkpoint.cuda -or $receipt.checkpoint.completed -ne $wanted -or
            $receipt.resumed_after -ne $previous -or $receipt.gpu_stage.peak_reserved_bytes -le 0 -or
            $receipt.gpu_stage.incremental_reserved_bytes -ne $receipt.gpu_stage.peak_reserved_bytes -or
            ($receipt.schedule|ConvertTo-Json -Depth 20 -Compress) -cne ($plan|ConvertTo-Json -Depth 20 -Compress)) {
            throw 'Unexpected CUDA stage receipt'
        }
        [ordered]@{Seconds=$watch.Elapsed.TotalSeconds;Admission=$admission;Receipt=$receipt}|
            ConvertTo-Json -Depth 64|Set-Content -LiteralPath "$prefix.json" -Encoding utf8NoBOM
    }
    Confirm-MeshFlowReceipts $wanted
    for ($i=1;$i -le $wanted;$i++) {
        $name='step-{0:d2}' -f $i
        Write-MeshCudaReport (Compare-MeshCpuStep $i) (Join-Path $out "$name.cpu.json")
        if ($ReferenceRun) {
            $packet=Join-Path $scratch "caddy-schedule-$ReferenceRun/$stage/$name.bin"
            $descriptor=Join-Path $out "$name.json"
            $row=$null
            try {
                & (Join-Path $PSScriptRoot 'Compare-Flow.ps1') -Caddy -Schedule $plan -Descriptor $descriptor -Packet $packet |
                    ForEach-Object {$row=$_}
            } catch {
                if (!$row -or $row.Passed){throw}
            }
            Write-MeshCudaReport $row (Join-Path $out "$name.python.json")
        }
    }
}
if($failures.Count){throw "Numerical mismatch or incomplete receipt at $($failures -join ', ')"}
Write-Host "All requested steps passed for $Run"
