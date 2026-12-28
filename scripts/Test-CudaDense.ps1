#Requires -Version 7.4
# Compare native dense stages with existing isolated CPU tensors.
# Run from a private shell. -CheckOnly verifies receipts without loading a model.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ConditioningRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$StructureRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [ValidateSet('encode','structure')][string[]]$Stages=@('encode','structure'),
    [switch]$CheckOnly,
    [switch]$Resume,
    [switch]$Cpu
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$reference=Join-Path $scratch "conditioning-$ConditioningRun"
$dense=Join-Path $scratch "decoder-$StructureRun"
$latent=Join-Path $scratch "native-worker-$WorkerRun/probes/flow-Structure/step-12.f32"
$source=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/caddy-input/input.png')).Path
$fixture=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
$weights=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json') -Raw|ConvertFrom-Json
$destination=Join-Path $scratch "cuda-dense-$Run"
$failures=[Collections.Generic.List[string]]::new()

function Confirm-MeshTensor([string]$Path,[long]$Bytes,[string]$Expected) {
    $item=Get-Item -LiteralPath $Path
    if ($item.LinkType -or $item.PSIsContainer -or ($Bytes -and $item.Length -ne $Bytes) -or (Get-FileHash -LiteralPath $Path).Hash -ne $Expected) {
        throw "Unexpected input or output at $Path"
    }
}

function Assert-MeshComparison($Row,[long]$Count,[string]$Digest,[double]$Rms,[double]$Peak,[string]$Label) {
    if ($Row.reference_sha256 -ne $Digest -or $Row.count -ne $Count) {throw "Wrong reference for $Label"}
    $errorRms=[double]$Row.root_mean_square_error
    $errorPeak=[double]$Row.max_absolute_error
    if (!($errorRms -ge 0 -and $errorRms -le $Rms -and $errorPeak -ge 0 -and $errorPeak -le $Peak)) {$failures.Add($Label)}
    [pscustomobject]@{Stage=$Label;Count=$Count;RMSE=$errorRms;Peak=$errorPeak;Cosine=$Row.cosine_similarity}
}

if ($CheckOnly -or $Resume) {
    $item=Get-Item -LiteralPath $destination
    if ($item.LinkType -or !$item.PSIsContainer){throw 'Expected a private result directory'}
} else {
    $null=New-Item -ItemType Directory -Path $destination
}
if (!$CheckOnly) {
    $mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda:(!$Cpu)
}
foreach ($choice in $Stages) {
    $stage=$choice.ToLowerInvariant()
    $out=Join-Path $destination $stage
    $receipt=Join-Path $destination "$stage.json"
    $options=@('model',$stage,'--output',$out)
    if ($stage -eq 'encode') {
        $label='Dino'
        Confirm-MeshTensor $source 0 $fixture.source
        $options+=@('--image',$source,'--storage','f16','--attention','sdpa','--compare',$reference)
        $headers=@{}
        foreach ($side in 512,1024) {
            $h=Get-Content -Raw -LiteralPath (Join-Path $reference "reference-$side.json")|ConvertFrom-Json
            if ($h.source_sha256 -ne $fixture.source -or $h.side -ne $side -or $h.dino -ne $weights.dino.sha256 -or
                $h.torch -ne '2.11.0+cu128' -or $h.device -ne 'cpu' -or $h.dtype -ne 'torch.float32' -or $h.bytes -ne ((($side/16)*($side/16)+5)*4096)) {
                throw "Mismatched DINOv3 reference at $side"
            }
            Confirm-MeshTensor (Join-Path $reference "conditioning-$side.f32") $h.bytes $h.sha256
            $headers[$side]=$h
        }
    } else {
        $label='DecodeStructure'
        $options+=@('--latent',$latent,'--precision','f32','--resolution','32','--compare',$dense)
        $h=Get-Content -Raw -LiteralPath (Join-Path $dense 'reference.json')|ConvertFrom-Json
        if ($h.device -ne 'cpu' -or $h.version -ne '2.11.0+cu128' -or $h.dtype -ne 'torch.float32' -or
            $h.weights -ne $weights.shape.sha256 -or $h.occupancy -ne $fixture.grid32.sha256) {throw 'Mismatched dense reference'}
        Confirm-MeshTensor $latent 524288 $fixture.structure
        Confirm-MeshTensor (Join-Path $dense 'logits-64.f32') 1048576 $h.logits
        Confirm-MeshTensor (Join-Path $dense 'occupancy-32.u8') 32768 $h.occupancy
    }
    if (!(Test-Path -LiteralPath $receipt)) {
        if ($CheckOnly) {throw "Missing $stage receipt"}
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB of host RAM'}
        $admission=$null
        if (!$Cpu) {
            $options+='--cuda'
            $admission=& $mesh --output-format json model admission --variant turbo --exporter hybrid|ConvertFrom-Json
            if ($LASTEXITCODE -or !$admission.eligible -or $admission.required_free_mib -lt 20294) {
                throw "Full Turbo envelope unavailable. $($admission.reason)"
            }
        }
        $watch=[Diagnostics.Stopwatch]::StartNew()
        $result=& $native --output-format json @options
        $watch.Stop()
        if ($LASTEXITCODE) {throw "Native $stage failed with $LASTEXITCODE"}
        [ordered]@{Seconds=$watch.Elapsed.TotalSeconds;Admission=$admission;Receipt=($result|ConvertFrom-Json -Depth 60)} |
            ConvertTo-Json -Depth 64|Set-Content -LiteralPath $receipt -Encoding utf8NoBOM
    }
    $record=Get-Content -Raw -LiteralPath $receipt|ConvertFrom-Json -Depth 64
    $value=$record.Receipt
    if ($Cpu) {
        if ($value.gpu_stage -or $record.Admission) {throw 'Unexpected device activity in CPU control'}
    } else {
        $device=$value.gpu_stage
        & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $device
        if (!$record.Admission.eligible -or $record.Admission.safety_mib -lt 2048 -or $device.stage -cne $label -or
            $device.peak_reserved_bytes -le 0 -or $device.peak_reserved_bytes -gt 12GB -or $device.incremental_reserved_bytes -ne $device.peak_reserved_bytes) {
            throw "Invalid CUDA $stage receipt"
        }
        Write-Host ("{0}: reserved peak {1:n1} MiB in {2:n2}s" -f $label,($device.peak_reserved_bytes/1MB),$record.Seconds)
    }
    if ($stage -eq 'encode') {
        if ($value.weights.verified_sha256 -ne $weights.dino.sha256 -or $value.sequences.Count -ne 2){throw 'Unexpected encoder'}
        foreach ($side in 512,1024) {
            $seq=$value.sequences|Where-Object {$_.preparation.resolution -eq $side}
            $h=$headers[$side]
            if ($seq.storage -ne 'f16' -or $seq.attention -ne 'sdpa' -or $seq.preparation.pixel_sha256 -ne $h.pixel_sha256 -or
                $seq.preparation.source_sha256 -ne $fixture.source -or $seq.bytes -ne $h.bytes) {throw 'Input or precision mismatch'}
            Confirm-MeshTensor (Join-Path $out "conditioning-$side.f32") $h.bytes $seq.sha256
            Assert-MeshComparison $seq.comparison ($h.bytes/4) $h.sha256 0.00005 0.001 "Dino$side"
            if (!($seq.comparison.cosine_similarity -ge 0.999999)) {$failures.Add("Dino$side cosine")}
            if ($Cpu -and $seq.sha256 -ne $fixture."conditioning$side") {throw 'CPU token digest changed'}
        }
    } else {
        if ($value.precision -ne 'f32' -or $value.weights.verified_sha256 -ne $h.weights -or $value.latent_sha256 -ne $h.latent -or $value.side -ne 32) {
            throw 'Dense settings or input mismatch'
        }
        Confirm-MeshTensor (Join-Path $out 'logits-64.f32') 1048576 $value.logits_sha256
        Confirm-MeshTensor (Join-Path $out 'occupancy-32.u8') 32768 $value.occupancy_sha256
        Assert-MeshComparison $value.comparison 262144 $h.logits 0.001 0.005 $label
        if ($value.differing_cells -ne 0 -or $value.occupancy_sha256 -ne $h.occupancy -or $value.occupied -ne $h.count) {
            $failures.Add("Dense mask differs at $($value.differing_cells) cells")
        }
    }
}
if ($failures.Count) {throw "Numerical mismatch at $($failures -join ', ')"}
Write-Host "All requested dense checks passed for $Run"
