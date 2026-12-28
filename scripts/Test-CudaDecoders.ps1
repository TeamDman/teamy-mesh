#Requires -Version 7.4
# Evaluate only the pinned 44-cell fixture or the saved synthetic caddy.
# Use a dedicated shell. CheckOnly never initializes an accelerator.
[CmdletBinding(DefaultParameterSetName='Caddy')]
param(
    [Parameter(Mandatory,ParameterSetName='Caddy')][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory,ParameterSetName='Fixture')][string]$Fixture,
    [Parameter(Mandatory)][string]$Reference,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$Resume,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$folder=Join-Path $scratch "cuda-decoders-$Run"
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$Reference=(Resolve-Path -LiteralPath $Reference).Path
if ($PSCmdlet.ParameterSetName -eq 'Fixture') {
    $root=(Resolve-Path -LiteralPath $Fixture).Path
    $files=@{
        coarse=@('mask-32.u8','3b948a5734e4e985405d8ea6e772541f22734500ecc6069a3dd85e353cc3f9a3')
        fine=@('mask-64.u8','cf6451ea71357f7c97f975029cedd163f057f4e9370c61d74c0b0072a5eb1267')
        shape=@('shape.f32','d4f77a136a4e79942efb188b64b56e4f6cad119655c852c95c9426f6f1c412e4')
        paint=@('texture.f32','b22591cbed887aefe9b5dc53c3346f23f6aa39bfe98dd1de2f1a0d059b88716b')
    }
    $files.cascade=$files.shape.Clone()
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
    . (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1') -Cuda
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
        $admission=& $mesh --output-format json model admission --variant turbo --exporter hybrid|ConvertFrom-Json
        if ($LASTEXITCODE -or !$admission.eligible -or $admission.required_free_mib -lt 20294) {throw "GPU unavailable. $($admission.reason)"}
        $options=@('--target',$stage,'--occupancy',$mask[0],'--latent',$latent[0],'--precision','f32','--output',$destination,'--cuda')
        if ($stage -eq 'texture') {$options+=@('--guide',(Join-Path $folder 'surface/subdivisions.bin'))}
        Write-Host "Measuring $stage with $($admission.free_mib) MiB free"
        $timer.Restart()
        $raw=& $native --output-format json model decode @options
        $timer.Stop()
        if ($LASTEXITCODE) {throw "CUDA $stage failed"}
        $report=$raw|ConvertFrom-Json -Depth 32
        [ordered]@{Seconds=$timer.Elapsed.TotalSeconds;Admission=$admission;Report=$report}|
            ConvertTo-Json -Depth 40|Set-Content -LiteralPath $receipt -Encoding utf8NoBOM
    }
    $saved=Get-Content -LiteralPath $receipt -Raw|ConvertFrom-Json -Depth 40
    $record=Get-Content -LiteralPath (Join-Path $destination 'decode.json') -Raw|ConvertFrom-Json -Depth 32
    & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $record.gpu_stage
    if (($record|ConvertTo-Json -Depth 32 -Compress) -cne ($saved.Report|ConvertTo-Json -Depth 32 -Compress) -or
        $record.target -ne $stage -or $record.precision -ne 'f32' -or $record.latent_sha256 -ne $latent[1] -or
        $record.occupancy_sha256 -ne $mask[1] -or $record.gpu_stage.stage -ne "Decode$stage" -or
        $record.gpu_stage.peak_reserved_bytes -le 0 -or $record.gpu_stage.peak_reserved_bytes -gt 12GB -or
        $record.gpu_stage.incremental_reserved_bytes -ne $record.gpu_stage.peak_reserved_bytes -or
        !$saved.Admission.eligible -or $saved.Admission.safety_mib -lt 2048) {
        throw "Inconsistent $stage receipt"
    }
    [pscustomobject]@{Stage=$stage;Seconds=$saved.Seconds;PeakReservedMiB=$record.gpu_stage.peak_reserved_bytes/1MB;Cells=$record.output_cells}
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
