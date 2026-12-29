#Requires -Version 7.4
# CPU replay of the synthetic Hybrid export. No model, VM or CUDA context.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TraceRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$DecoderRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput,
    [switch]$TemporaryDecoders,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if ($TemporaryDecoders -and !$DecoderRun) {throw 'Specify the matching decoder run'}
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$folder=Join-Path $base "contour-replay-$Run"
$trace=Join-Path $base "caddy-trace-$TraceRun/capture"
$probe=Join-Path $PSScriptRoot 'Test-CaddyTrace.ps1'
$parts=@(& $probe -Run $TraceRun -CheckOnly -Contour -TemporaryOutput:$TemporaryOutput -Executable $mesh)
if ($parts.Count -notin 20,30) {throw 'Incomplete contour capture'}
$options=@('--reference',$trace)
if ($DecoderRun) {
    $root=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryDecoders
    $raw=@(& $probe -Run $DecoderRun -CheckOnly -Decoders -TemporaryOutput:$TemporaryDecoders -Executable $mesh)
    for ($i=0;$i -lt 8;$i++) {
        if ($raw[$i].Hash -cne $parts[$i].Hash) {throw 'Different terminal tensors'}
    }
    $options+=@('--decoders',(Join-Path $root "caddy-trace-$DecoderRun/capture"))
}
$output=Join-Path $folder 'comparison.json'
if (!$CheckOnly) {
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
    $null=New-Item -Path $folder -ItemType Directory
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $text=& $mesh --output-format json model compare-contour @options
    $timer.Stop()
    if ($LASTEXITCODE) {throw 'Native contour replay failed'}
    $text|Set-Content -LiteralPath $output -Encoding utf8NoBOM
    Write-Host ("Replayed export stages in {0:n3} s" -f $timer.Elapsed.TotalSeconds)
}
$item=Get-Item -LiteralPath $output
if ($item.LinkType -or $item.Length -gt 1MB) {throw 'Invalid comparison receipt'}
$summary=Get-Content -LiteralPath $output -Raw|ConvertFrom-Json -Depth 32
if ($summary.reference_glb_sha256 -ne (Get-FileHash -LiteralPath "$trace/model.glb").Hash -or
    $summary.voxels -ne [int]$parts[9].Shape -or $summary.corners -ne [int]$parts[10].Shape -or
    $summary.cleanup_report.smoothing_pairs -ne 20 -or $summary.cleanup_report.contour -cne 'dual' -or
    $summary.midpoint_rounds.Count -notin (1..160)) {throw 'Mismatched replay basis'}
if ($parts.Count -eq 30) {
    $graph=$summary.partition
    if ($graph.cells -ne [int]($parts[24].Shape.Split('x')[0]) -or $graph.shell_points -ne [int]($parts[21].Shape.Split('x')[0]) -or
        $graph.captured_graph.nodes -ne [int]($parts[27].Shape.Split('x')[0]) -or
        $graph.captured_graph.nodes + $graph.shell_cells + $graph.fixed_exterior_cells -ne $graph.cells -or
        $graph.captured_graph.nodes -ne $graph.rebuilt_graph.nodes -or $graph.capacity_words -ne $graph.captured_graph.nodes * 6 -or
        $graph.changed_capacity_words -gt $graph.capacity_words) {throw 'Unexpected partition graph'}
    $tet=$graph.delaunay
    if ($tet.shared_interior+$tet.native_only -ne $tet.native_interior -or
        $tet.shared_interior+$tet.reference_only -ne $tet.reference_interior -or
        $tet.reference_interior -le 0 -or $tet.reference_interior -gt $graph.cells -or
        $tet.native_interior -le 0 -or $tet.native_hull_faces -lt 4 -or
        $tet.reference_hull_faces -lt 4) {throw 'Inconsistent Delaunay comparison'}
    foreach ($cut in $graph.captured_graph,$graph.rebuilt_graph) {
        if ($cut.changed_labels -gt $cut.nodes -or $cut.reference_source_cells -gt $cut.nodes -or
            $cut.native_source_cells -gt $cut.nodes -or ![double]::IsFinite($cut.native_cost) -or ![double]::IsFinite($cut.reference_cost) -or
            $cut.reference_cost -lt 0 -or $cut.native_cost -lt 0) {throw 'Invalid partition costs'}
    }
}
foreach ($round in $summary.midpoint_rounds) {
    if ($round.candidates -lt $round.selected -or $round.selected -lt 0 -or $round.pairs_sha256 -cnotmatch '^[0-9a-f]{64}$') {
        throw 'Invalid collapse decisions'
    }
}
function Confirm-MeshSurfaceDelta($Delta,[int]$First) {
    if ($parts[$First].Shape -cne "$($Delta.reference_points)x3" -or
        $parts[$First+1].Shape -cne "$($Delta.reference_triangles)x3" -or
        $Delta.native_points -le 0 -or $Delta.native_triangles -le 0) {throw 'Unexpected replay shape'}
    if ($Delta.exact -and ($Delta.reference_points -ne $Delta.native_points -or
        $Delta.reference_triangles -ne $Delta.native_triangles -or
        $Delta.changed_triangles -ne 0 -or $Delta.changed_components -ne 0)) {throw 'Inconsistent exact flag'}
}
function Confirm-MeshSurfaceDistance($Reading,$Points,$Faces) {
    if ($Reading.vertices -ne $Points -or $Reading.centroids -ne $Faces -or
        $Reading.rms -lt 0 -or $Reading.peak+1e-8 -lt $Reading.rms -or
        ![double]::IsFinite($Reading.peak) -or ![double]::IsFinite($Reading.rms)) {throw 'Invalid directed distance'}
}
Confirm-MeshSurfaceDelta $summary.dual 12
if (!$CheckOnly -or $summary.PSObject.Properties['device_dual']) {
    Confirm-MeshSurfaceDelta $summary.device_dual 12
    Confirm-MeshSurfaceDelta $summary.device_split 14
    Confirm-MeshSurfaceDelta $summary.device_from_field 16
    if (!$summary.device_dual.exact -or !$summary.device_split.exact) {
        throw 'Device-order contour replay differs from the recorded vertex or triangle buffers'
    }
}
Confirm-MeshSurfaceDelta $summary.split 14
Confirm-MeshSurfaceDelta $summary.cleanup 16
Confirm-MeshSurfaceDelta $summary.from_field 16
foreach ($kind in 'midpoint','reduction') {
    $result=$summary.$kind
    Confirm-MeshSurfaceDelta $result 18
    Confirm-MeshSurfaceDistance $summary.($kind+'_to_reference') $result.native_points $result.native_triangles
    Confirm-MeshSurfaceDistance $summary.('reference_to_'+$kind) $result.reference_points $result.reference_triangles
}
if ($DecoderRun) {
    $closing=$summary.closing
    $signed=$closing.field
    if ($signed.recorded_corners -ne $summary.corners -or $signed.different_signs -gt $signed.recorded_corners -or
        $signed.band_samples -le 0 -or $signed.band_samples -gt $signed.recorded_corners -or
        $signed.inside_iou -lt 0 -or $signed.inside_iou -gt 1 -or $signed.band_rmse -gt $signed.band_peak+1e-8 -or
        $closing.cleanup.contour -cne 'closing') {throw 'Invalid closing receipt'}
    Confirm-MeshSurfaceDelta $closing.ordered 16
    Confirm-MeshSurfaceDistance $closing.closing_to_reference $closing.ordered.native_points $closing.ordered.native_triangles
    Confirm-MeshSurfaceDistance $closing.reference_to_closing $closing.ordered.reference_points $closing.ordered.reference_triangles
    $solid=$summary.solid
    $counts=$solid.cleanup.solid
    if ($solid.cleanup.contour -ne 'solid' -or $counts.tetrahedra -ne ($counts.shell_cells + $counts.exterior_cells + $counts.free_cells) -or
        $counts.sites -gt $counts.shell_points -or $counts.sites -le 4 -or $counts.solid_cells -lt $counts.shell_cells -or
        $counts.boundary_triangles -lt 4 -or $solid.field.band_samples -ne $signed.band_samples -or
        $solid.field.recorded_corners -ne $summary.corners -or $solid.field.different_signs -gt $summary.corners -or
        $solid.field.band_rmse -gt $solid.field.band_peak+1e-8) {throw 'Invalid independent graph-cut surface'}
    Confirm-MeshSurfaceDelta $solid.ordered 16
    Confirm-MeshSurfaceDistance $solid.closing_to_reference $solid.ordered.native_points $solid.ordered.native_triangles
    Confirm-MeshSurfaceDistance $solid.reference_to_closing $solid.ordered.reference_points $solid.ordered.reference_triangles
    if ($parts.Count -eq 30) {
        if (!$CheckOnly -or $summary.PSObject.Properties['band']) {
            $band=$summary.band
            $rebuilt=$band.reconstruction
            $stats=$rebuilt.cleanup.solid
            if ($band.changed_closest_components -ne 0 -or $band.peak_closest_error -ne 0 -or
                $band.changed_shell_components -ne 0 -or $band.changed_site_components -ne 0 -or
                $band.band_differences -ne 0 -or $rebuilt.field.band_rmse -ne 0 -or
                $rebuilt.field.band_peak -ne 0 -or $rebuilt.field.inside_iou -ne 1 -or
                $rebuilt.field.recorded_corners -ne $summary.corners -or
                $rebuilt.field.different_signs -ne 0 -or $rebuilt.field.band_samples -ne $signed.band_samples -or
                $stats.sites -ne $graph.recorded_sites -or $stats.shell_points -ne $graph.shell_points -or
                $stats.tetrahedra -ne $graph.cells -or $stats.boundary_triangles -lt 4 -or
                $stats.shell_cells -ne $graph.shell_cells -or $stats.exterior_cells -ne $graph.fixed_exterior_cells -or
                !$band.dual.exact -or !$band.split.exact -or $rebuilt.ordered.changed_triangles -ne 0) {
                throw 'The independently fitted eight-centroid field or contour differs from the caddy recording'
            }
            Confirm-MeshSurfaceDelta $band.dual 12
            Confirm-MeshSurfaceDelta $band.split 14
            Confirm-MeshSurfaceDelta $rebuilt.ordered 16
            Confirm-MeshSurfaceDistance $rebuilt.closing_to_reference $rebuilt.ordered.native_points $rebuilt.ordered.native_triangles
            Confirm-MeshSurfaceDistance $rebuilt.reference_to_closing $rebuilt.ordered.reference_points $rebuilt.ordered.reference_triangles
        }
        $est=$summary.partition_field
        $grid=$est.reconstruction
        if ($est.centroid_distance_cap -le 0 -or $est.centroid_peak -gt $est.centroid_distance_cap -or
            $est.changed_solid_labels -gt $summary.partition.cells -or $est.changed_shell_labels -gt $summary.partition.cells -or
            $est.boundary_triangles -le 0 -or $grid.field.recorded_corners -ne $summary.corners -or
            $grid.field.different_signs -gt $summary.corners -or $grid.field.band_samples -ne $signed.band_samples -or
            $grid.field.inside_iou -lt 0 -or $grid.field.inside_iou -gt 1 -or
            $grid.field.band_rmse -gt $grid.field.band_peak+1e-8) {throw 'Invalid partition field'}
        Confirm-MeshSurfaceDelta $grid.ordered 16
        Confirm-MeshSurfaceDistance $grid.closing_to_reference $grid.ordered.native_points $grid.ordered.native_triangles
        Confirm-MeshSurfaceDistance $grid.reference_to_closing $grid.ordered.reference_points $grid.ordered.reference_triangles
    }
} elseif ($summary.PSObject.Properties['closing'] -and $summary.closing) {throw 'Unexpected raw surface input'}
$summary
