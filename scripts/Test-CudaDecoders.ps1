#Requires -Version 7.4
# Evaluate only the pinned 44-cell fixture or the saved synthetic caddy.
# Use a dedicated shell. CheckOnly never initializes an accelerator.
[CmdletBinding(DefaultParameterSetName='Caddy')]
param(
    [Parameter(Mandatory,ParameterSetName='Caddy')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory,ParameterSetName='Fixture')][string]$Fixture,
    [Parameter(Mandatory,ParameterSetName='Trace')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [Parameter(Mandatory,ParameterSetName='Caddy')][Parameter(Mandatory,ParameterSetName='Fixture')][string]$Reference,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$Resume,
    [switch]$Stream,
    [Parameter(ParameterSetName='Trace')][switch]$Cpu,
    [Parameter(ParameterSetName='Trace')][ValidateSet('f32','bf16')][string]$Precision='f32',
    [Parameter(ParameterSetName='Trace')][switch]$CacheNeighbors,
    [Parameter(ParameterSetName='Trace')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$LayerRun,
    [Parameter(ParameterSetName='Trace')][ValidateSet('gather','wide','fixed','matrix','grid')][string]$Batch,
    [Parameter(ParameterSetName='Trace')][switch]$TemporaryOutput,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
if ($Cpu -and $Stream) {throw '-Stream requires CUDA'}
if ($Precision -eq 'bf16' -and !$Stream){throw 'Select -Stream for a CUDA bf16 control'}
$backend=if ($Cpu) {'cpu'}else{'cuda'}
if ($CacheNeighbors -and !$Stream){throw 'Use -CacheNeighbors with -Stream'}
$runRoot=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
if ($Batch -and !$LayerRun){throw 'Use -Batch only with -LayerRun'}
if ($LayerRun) {
    if (!$CacheNeighbors -or $Precision -ne 'bf16'){throw 'Use -LayerRun with -CacheNeighbors and -Precision bf16'}
    $null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -Run $LayerRun -CheckOnly -DecoderLayers
    $layers=(Get-Item -LiteralPath (Join-Path $scratch "caddy-trace-$LayerRun/capture")).FullName
}
$folder=Join-Path $runRoot "$backend-decoders-$Run"
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $runRoot
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
if ($PSCmdlet.ParameterSetName -ne 'Trace') { $Reference=(Resolve-Path -LiteralPath $Reference).Path }
if ($PSCmdlet.ParameterSetName -eq 'Fixture') {
    $root=(Resolve-Path -LiteralPath $Fixture).Path
    $files=@{
        coarse=@('mask-32.u8','3b948a5734e4e985405d8ea6e772541f22734500ecc6069a3dd85e353cc3f9a3')
        fine=@('mask-64.u8','cf6451ea71357f7c97f975029cedd163f057f4e9370c61d74c0b0072a5eb1267')
        shape=@('shape.f32','d4f77a136a4e79942efb188b64b56e4f6cad119655c852c95c9426f6f1c412e4')
        paint=@('texture.f32','b22591cbed887aefe9b5dc53c3346f23f6aa39bfe98dd1de2f1a0d059b88716b')
    }
    $files.cascade=$files.shape.Clone()
} elseif ($PSCmdlet.ParameterSetName -eq 'Trace') {
    # Keep the measured reference grid for both high resolution decoders.
    # A different cascade prediction would invalidate row correspondence.
    $null=& (Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1') -CheckOnly -Run $TraceRun -Executable $mesh
    $root=(Resolve-Path -LiteralPath (Join-Path $scratch "caddy-trace-$TraceRun/capture")).Path
    $report=Get-Content -Raw -LiteralPath (Join-Path $root 'trace.json')|ConvertFrom-Json -Depth 64
    $hash=@{}
    foreach ($part in $report.parts) { $hash[$part.name]=$part.sha256 }
    $files=@{
        coarse=@('occupancy-32.u8',$hash['occupancy-32'])
        fine=@('occupancy-64.u8',$hash['occupancy-64'])
        cascade=@('shape512.f32',$hash['shape512'])
        shape=@('shape1024.f32',$hash['shape1024'])
        paint=@('texture.f32',$hash['texture'])
    }
} else {
    $root=(Resolve-Path -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun/probes")).Path
    $pin=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json')|ConvertFrom-Json
    $files=@{
        coarse=@('occupancy-32.u8',$pin.grid32.sha256)
        fine=@('decode-Cascade/occupancy-64.u8',$pin.grid64.sha256)
        cascade=@('flow-Shape512/step-04.f32',$pin.coarse)
        shape=@('flow-Shape1024/step-04.f32',$pin.shape)
        paint=@('flow-Texture/step-12.f32',$pin.texture)
    }
}
foreach ($item in $files.Values) {
    $item[0]=Join-Path $root $item[0]
    $entry=Get-Item -LiteralPath $item[0]
    if ($entry.LinkType -or $entry.Length -gt 4MB -or (Get-FileHash -LiteralPath $item[0]).Hash -ne $item[1]) {
        throw "Invalid synthetic input $($entry.Name)"
    }
}
if ($CheckOnly -or $Resume) {
    $existing=Get-Item -LiteralPath $folder
    if (!$existing.PSIsContainer -or $existing.LinkType) {throw 'Expected an existing private run'}
} else {
    $null=New-Item -ItemType Directory -Path $folder
}
if (!$CheckOnly) {
    $native=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda:(!$Cpu)
}
$timer=[Diagnostics.Stopwatch]::new()
foreach ($stage in 'cascade','surface','texture') {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $mask=if ($stage -eq 'cascade') {$files.coarse} else {$files.fine}
    $latent=switch ($stage) { 'cascade' {$files.cascade} 'surface' {$files.shape} 'texture' {$files.paint} }
    $destination=Join-Path $folder $stage
    $receipt=Join-Path $folder "$stage.json"
    if (!(Test-Path -LiteralPath $receipt)) {
        if ($CheckOnly -or (Test-Path -LiteralPath $destination)) {throw "Missing complete $stage receipt. Choose another run for an interrupted decoder."}
        if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB host RAM'}
        $admission=$null
        $options=@('--target',$stage,'--occupancy',$mask[0],'--latent',$latent[0],'--precision',$Precision,'--output',$destination)
        if ($Cpu) {
            if ($env:CUDA_VISIBLE_DEVICES -cne '-1') {throw 'The CPU test requires a private GPU-disabled shell'}
            Write-Host "Measuring $stage on CPU with one thread and float32"
        } else {
            $admission=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $mesh -Stage "decode-$stage"
            $options+='--cuda'
            if ($Stream) { $options+='--stream' }
            if ($CacheNeighbors) { $options+='--cache-neighbors' }
            if ($LayerRun -and $stage -ne 'cascade') {
                $options+='--layer-reference',$layers
                if ($Batch) {$options+='--batch',$Batch}
            }
            Write-Host "Measuring $stage with $($admission.free_mib) MiB free"
        }
        if ($stage -eq 'texture') {$options+=@('--guide',(Join-Path $folder 'surface/subdivisions.bin'))}
        $timer.Restart()
        $raw=& $native --output-format json model decode @options
        $timer.Stop()
        if ($LASTEXITCODE) {throw "$backend $stage failed"}
        $report=$raw|ConvertFrom-Json -Depth 32
        [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;Admission=$admission;Report=$report}|
            ConvertTo-Json -Depth 40|Set-Content -LiteralPath $receipt -Encoding utf8NoBOM
    }
    $saved=Get-Content -LiteralPath $receipt -Raw|ConvertFrom-Json -Depth 40
    $record=Get-Content -LiteralPath (Join-Path $destination 'decode.json') -Raw|ConvertFrom-Json -Depth 32
    if (($record|ConvertTo-Json -Depth 32 -Compress) -cne ($saved.Report|ConvertTo-Json -Depth 32 -Compress) -or
        $record.target -ne $stage -or $record.precision -ne $Precision -or $record.latent_sha256 -ne $latent[1] -or
        $record.occupancy_sha256 -ne $mask[1]) {throw "Inconsistent $stage receipt"}
    $measured=$record.PSObject.Properties['layers']
    if ($LayerRun -and $stage -ne 'cascade') {
        if (!$measured -or $measured.Value.Count -ne 204){throw "Missing $stage decoder layer comparisons"}
        $consistent=@($measured.Value|Where-Object matches).Count
        Write-Host "$stage matched $consistent / 204 reference digests"
    } elseif ($measured) {throw "Unexpected layer instrumentation"}
    $copy=$record.PSObject.Properties['cached_source_bytes']
    $bound=if($stage -eq 'cascade'){64MB}else{448MB}
    if (($CacheNeighbors -and (!$copy -or $copy.Value -le 0 -or $copy.Value -gt $bound)) -or (!$CacheNeighbors -and $copy)) {
        throw "Unexpected source cache size in $stage"
    }
    $selection=$record.PSObject.Properties['batch']
    $expectedPage=2048
    if ($Batch -and $stage -ne 'cascade') {
        if (!$selection -or $selection.Value -ne $Batch) {throw "Unexpected matrix batching in $stage"}
        $expectedPage=switch ($Batch) { 'grid' {3670016} 'matrix' {1048576} default {155344} }
    } elseif ($selection) {throw "Unexpected batching control in $stage"}
    $paged=$record.PSObject.Properties['host_page_rows']
    if (($Stream -and (!$paged -or $paged.Value -ne $expectedPage)) -or (!$Stream -and $paged)) {
        throw "Unexpected decoder page control in $stage"
    }
    foreach ($name in $record.files.PSObject.Properties.Name) {
        if ($name -notmatch '^[a-zA-Z0-9_-]+\.[a-z0-9]+$') {throw 'Unexpected decoder file name'}
        $output=Get-Item -LiteralPath (Join-Path $destination $name)
        if ($output.LinkType -or $output.Length -gt 300MB -or (Get-FileHash -LiteralPath $output.FullName).Hash -ne $record.files.$name) {
            throw "Invalid saved $stage artifact"
        }
    }
    $reserved=$null
    if ($Cpu) {
        if ($record.gpu_stage -or $saved.Admission) {throw "Unexpected GPU in $stage CPU receipt"}
    } else {
        & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $record.gpu_stage -Admission $saved.Admission -RequireLimit:$Stream
        if ($record.gpu_stage.stage -ne "Decode$stage" -or
            $record.gpu_stage.peak_reserved_bytes -le 0 -or $record.gpu_stage.peak_reserved_bytes -gt 12GB -or
            $record.gpu_stage.incremental_reserved_bytes -ne $record.gpu_stage.peak_reserved_bytes -or
            !$saved.Admission.eligible -or $saved.Admission.safety_mib -lt 2048) {
            throw "Inconsistent $stage GPU receipt"
        }
        $reserved=$record.gpu_stage.peak_reserved_bytes/1MB
    }
    [pscustomobject]@{Stage=$stage;Seconds=$saved.Seconds;PeakReservedMiB=$reserved;Cells=$record.output_cells}
}
if ($PSCmdlet.ParameterSetName -eq 'Trace') {
    $left=[IO.File]::ReadAllBytes($files.fine[0])
    $right=[IO.File]::ReadAllBytes((Join-Path $folder 'cascade/occupancy-64.u8'))
    if ($left.Length -ne 262144 -or $right.Length -ne $left.Length) {throw 'Expected two 64-cubed masks'}
    $referenceOnly=0
    $nativeOnly=0
    $common=0
    for ($i=0;$i -lt $left.Length;$i++) {
        if ($left[$i] -gt 1 -or $right[$i] -gt 1) {throw 'Expected binary masks'}
        if ($left[$i] -and $right[$i]) {$common++}
        elseif ($left[$i]) {$referenceOnly++}
        elseif ($right[$i]) {$nativeOnly++}
    }
    [pscustomobject]@{Common=$common;ReferenceOnly=$referenceOnly;NativeOnly=$nativeOnly;Exact=($nativeOnly+$referenceOnly -eq 0)}
    if ($hash.ContainsKey('cells')) {
        $comparison=& $mesh --output-format json model compare --capture $root --surface (Join-Path $folder 'surface') --appearance (Join-Path $folder 'texture')
        if ($LASTEXITCODE) {throw 'Could not align decoder arrays'}
        $row=$comparison|ConvertFrom-Json -Depth 32
        if ($row.reference_device -ne 'cuda' -or $row.native_precision -ne $Precision -or $row.matching_latents -ne 'both') {
            throw 'Unexpected capture or input precision'
        }
        $path=Join-Path $folder 'comparison.json'
        if (!$CheckOnly -and !(Test-Path -LiteralPath $path)) {$comparison|Set-Content -LiteralPath $path -Encoding utf8NoBOM}
        Write-Host "Recorded strict decoder verdict $($row.passed). Mismatched decisions $($row.bit_differences -join ', '), diagonals $($row.changed_diagonal_pairs)"
        $row
    }
    Write-Host "Used reference latents and masks. Compare the exported appearance independently in $folder"
    return
}
$argsForComparison=@('--surface',(Join-Path $folder 'surface'),'--appearance',(Join-Path $folder 'texture'),'--reference',$Reference)
$raw=& $mesh --output-format json model compare @argsForComparison
if ($LASTEXITCODE) {throw 'Could not compare decoder packet'}
$aligned=$raw|ConvertFrom-Json
$path=Join-Path $folder 'comparison.json'
if (!$CheckOnly -and !(Test-Path -LiteralPath $path)) {$raw|Set-Content -LiteralPath $path -Encoding utf8NoBOM}
$aligned
if ($PSCmdlet.ParameterSetName -eq 'Fixture') {
    $pair=@{Fixture=$root;Cascade=(Join-Path $folder 'cascade');Surface=(Join-Path $folder 'surface');Texture=(Join-Path $folder 'texture');Packet=$Reference}
    & (Join-Path $PSScriptRoot 'Compare-Sparse.ps1') @pair
} elseif ((Get-FileHash -LiteralPath (Join-Path $folder 'cascade/occupancy-64.u8')).Hash -ne $pin.grid64.sha256) {
    throw 'CUDA cascade differs from the saved CPU grid'
}
if (!$aligned.passed) {throw 'CUDA decoder mismatch. Inspect the retained cell comparison.'}
Write-Host "CUDA decoder comparison passed for $Run"
