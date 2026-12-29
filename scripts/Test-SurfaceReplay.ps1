#Requires -Version 7.4
# CPU-only re-export from a saved synthetic VAE run. No worker or VM.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [ValidateSet('solid','closing','band')][string]$Contour='solid',
    [ValidateSet('planar','pec')][string]$UvMode='planar',
    [ValidateSet(42,43)][int]$Seed=42,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest

function Assert-MeshSurfaceCapacity {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
}
function Invoke-MeshSurface([string[]]$Options) {
    Assert-MeshSurfaceCapacity
    $text=& $mesh --output-format json @Options
    if ($LASTEXITCODE) {throw "Mesh $($Options[0]) failed"}
    $text | ConvertFrom-Json -Depth 64
}
function Get-MeshSurfaceFile([string]$Filename,[int]$Limit) {
    $item=Get-Item -LiteralPath $Filename
    if ($item.LinkType -or $item.Length -lt 1 -or $item.Length -gt $Limit) {throw "Unexpected file $($item.Name)"}
    $item
}

Assert-MeshSurfaceCapacity
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$root=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$worker=Join-Path $root "native-worker-$WorkerRun"
$probes=Join-Path $worker 'probes'
$folder=Join-Path $root "surface-replay-$Run"
$basis=Get-Content -LiteralPath "$worker/job.json" -Raw |ConvertFrom-Json -Depth 64
if ($basis.backend -cnotin 'native-cuda-bf16-vae','native-cuda-session' -or $basis.settings.seed -ne $Seed -or
    $basis.settings.variant -ne 'turbo' -or $basis.settings.exporter -ne 'rust') {throw 'Expected a matching synthetic VAE job'}
$null=& (Join-Path $PSScriptRoot 'Test-NativeReplay.ps1') -Seed $Seed -WorkerRun $WorkerRun -TemporaryOutput:$TemporaryOutput
$pinned=if ($Seed -eq 42) {
    @(
        '7b27485a124c3fa39ce4e25ffdf43c99e9350e1b76523907b55c6412f9fec201',
        'bb68de0487c228a6e59baaf5a596352b946a9a4ac72c46ed2bb38d948262a5fb',
        '3aa47f4d2d64ab92415d5042f57659b7fa8f777f2004e7664b9197715cf724e6',
        '4929bd437503f6e6bdd3580fbb2ad08d5bf0f7d06e26a074308bb1f1ca224300'
    )
} else {
    @(
        '3ce0b1a1ee2011a4ef3feb7365683e12dabc16d1df1708a70a80477e2476cb2f',
        'f4a684288495255c201ee44e946654bb2c2ef45113615ee8fd27d4b154340b79',
        'd4e36bc512b902f27601bdf73a095deb776255cc7497e8eec78003a6b0935947',
        '2ce07323b39f8d3c79126616a1989b385d4c13423378afa6748ef69622d3fe34'
    )
}
$inputs='decode-Cascade/occupancy-64.u8','decode-Surface/vertices.f32','decode-Surface/triangles.u32','decode-Texture/materials.f32'
for ($i=0; $i -lt $inputs.Count; $i++) {
    $inputFile=Get-MeshSurfaceFile (Join-Path $probes $inputs[$i]) 128MB
    if ((Get-FileHash -LiteralPath $inputFile.FullName).Hash -ne $pinned[$i]) { throw 'Expected the known synthetic VAE recording' }
}
$raw=Join-Path $folder 'expanded.glb'
$indexed=Join-Path $folder 'indexed.glb'
if (!$CheckOnly) {
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $null=New-Item -ItemType Directory -Path $folder
    $selectors=@('model','assemble','--surface',"$probes/decode-Surface",'--appearance',"$probes/decode-Texture",
        '--occupancy',"$probes/decode-Cascade/occupancy-64.u8",'--triangles','20000','--texture','1024','--remesh','128',
        '--contour',$Contour,'--postprocess','trim-smooth','--reduction','midpoint','--uv-mode',$UvMode,'--output',$raw)
    $built=Invoke-MeshSurface -Options $selectors
    $built |ConvertTo-Json -Depth 64|Set-Content -LiteralPath "$folder/assembly.json" -Encoding utf8NoBOM
    $export=Invoke-MeshSurface -Options @('export','--glb',$raw,'--part','indexed','--output',$indexed)
    $export |ConvertTo-Json -Depth 64|Set-Content -LiteralPath "$folder/export.json" -Encoding utf8NoBOM
}
$expandedFile=Get-MeshSurfaceFile $raw 16MB
$indexFile=Get-MeshSurfaceFile $indexed 16MB
$assembly=Get-MeshSurfaceFile "$folder/assembly.json" 1MB
$receipt=Get-MeshSurfaceFile "$folder/export.json" 1MB
$built=Get-Content -LiteralPath $assembly.FullName -Raw|ConvertFrom-Json -Depth 64
$export=Get-Content -LiteralPath $receipt.FullName -Raw|ConvertFrom-Json -Depth 64
if (!$CheckOnly -or $built.PSObject.Properties['export_timing']) {
    & (Join-Path $PSScriptRoot 'Assert-MeshExportTiming.ps1') -Timing $built.export_timing -ElapsedMs $built.progress.elapsed_ms
}
$settings=$built.postprocess
if ($settings.contour -ne $Contour -or $settings.mode -ne 'trim-smooth' -or $settings.smoothing_pairs -ne 20 -or
    $settings.reduction -ne 'midpoint' -or $settings.midpoint_rounds -le 0 -or !$built.volume_sampling -or
    $built.remesh -ne 128 -or $built.requested_triangles -ne 20000 -or $built.progress.elapsed_ms -le 0 -or
    $built.sha256 -ne (Get-FileHash -LiteralPath $raw).Hash -or $export.sha256 -ne (Get-FileHash -LiteralPath $indexed).Hash -or
    $built.progress.bytes_done -ne $expandedFile.Length -or $export.bytes -ne $indexFile.Length) {
    throw 'Inconsistent surface receipt'
}
$uv=$settings.PSObject.Properties['uv']
if ($UvMode -eq 'pec') {
    if (!$uv -or !$uv.Value) {throw 'Missing PEC atlas receipt'}
    $charts=$uv.Value
    if ($charts.regions -le 0 -or $charts.regions+$charts.splits -ne $built.charts -or
        $charts.projected+$charts.conformal -ne $built.charts -or $charts.covered_texels -lt 1 -or
        $charts.covered_texels+$charts.filled_texels -ne 1048576) {throw 'Inconsistent PEC coverage'}
} elseif ($uv -and $uv.Value) {
    throw 'Unexpected PEC receipt for planar UVs'
}
$graph=$null
if ($Contour -in 'solid','band') {
    $graph=$settings.solid
    if ($graph.sites -lt 4 -or $graph.sites -gt $graph.shell_points -or $graph.boundary_triangles -lt 4 -or
        $graph.tetrahedra -ne ($graph.free_cells + $graph.exterior_cells + $graph.shell_cells) -or
        $graph.solid_cells -lt $graph.shell_cells -or $graph.solid_cells -gt ($graph.shell_cells + $graph.free_cells)) {
        throw 'Invalid graph-cut receipt'
    }
}
$full=Invoke-MeshSurface -Options @('inspect','--glb',$raw,'--overlaps')
$compact=Invoke-MeshSurface -Options @('inspect','--glb',$indexed,'--overlaps')
foreach ($report in $full,$compact) {
    if ($report.triangles -ne $built.inspection.triangles -or $report.embedded_maps.Count -ne 2 -or
        !$report.overlaps.geometry.complete -or !$report.overlaps.uv.complete) {throw 'Incomplete extended inspection'}
}
if ($full.overlaps.geometry.overlapping_pairs -ne $compact.overlaps.geometry.overlapping_pairs -or
    $full.overlaps.uv.overlapping_pairs -ne $compact.overlaps.uv.overlapping_pairs -or
    $compact.vertices -gt $full.vertices) {throw 'Indexing changed the inspected surface'}
foreach ($yaw in 0,90,180) {
    $image=Join-Path $folder "view-$yaw.png"
    $options=@('preview','--glb',$raw,'--compare',$indexed,'--yaw',"$yaw",'--pitch','14',
        '--shading','studio','--texture-filter','bilinear','--width','900','--height','900')
    if (!$CheckOnly) {
        $options+=@('--output',$image)
        $view=Invoke-MeshSurface -Options $options
        $view |ConvertTo-Json -Depth 64 |Set-Content -LiteralPath "$folder/view-$yaw.json" -Encoding utf8NoBOM
    }
    $null=Get-MeshSurfaceFile $image 8MB
    $proof=Get-MeshSurfaceFile "$folder/view-$yaw.json" 1MB
    $view=Get-Content -LiteralPath $proof.FullName -Raw|ConvertFrom-Json -Depth 64
    if ($view.comparison.shared_pixels -lt 1 -or $view.comparison.silhouette_iou -ne 1 -or
        $view.comparison.different_pixels -ne 0 -or $view.comparison.mean_rgb_error -ne 0) {
        throw "Indexed preview mismatch at $yaw degrees"
    }
}
if ($Seed -eq 42) {
    Assert-MeshSurfaceCapacity
    $compare=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name qualify_views
    $reference=Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/turbo-hybrid-02/run-04'
    $observed=@(& $compare $mesh $reference $indexed)
    if ($LASTEXITCODE -or $observed.Count -ne 3) {throw 'Missing comparison with isolated Hybrid run 04'}
    if ($CheckOnly) {
        if (($observed -join '|') -cne ((Get-Content -LiteralPath "$folder/views.txt") -join '|')) {
            throw 'Changed archived view metrics'
        }
    } else {
        $observed|Set-Content -LiteralPath "$folder/views.txt" -Encoding utf8NoBOM
    }
    $observed|ForEach-Object {Write-Host $_}
}
[pscustomobject]@{
    Worker=$WorkerRun; Seed=$Seed; Contour=$Contour; UvMode=$UvMode; Graph=$graph; AssemblyMilliseconds=$built.progress.elapsed_ms
    Extracted=$built.extracted_triangles; Rounds=$settings.midpoint_rounds; Charts=$built.charts
    Triangles=$compact.triangles; Vertices=$compact.vertices; Components=$compact.components
    GeometryPairs=$compact.overlaps.geometry.overlapping_pairs; UvPairs=$compact.overlaps.uv.overlapping_pairs
    Review=$compact.review; Bytes=$export.bytes; ExpandedSha256=$built.sha256; IndexedSha256=$export.sha256
}
