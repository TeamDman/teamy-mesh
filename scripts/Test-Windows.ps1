#Requires -Version 7.4
[CmdletBinding()]
param(
    [string]$Executable,
    [switch]$Admission,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$VolumeRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run = [guid]::NewGuid().ToString('N')
)
$ErrorActionPreference = 'Stop'
if (!$Executable) { $Executable = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh }
Set-StrictMode -Version Latest
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
$oldHome = $env:TEAMY_MESH_HOME
$Executable = (Resolve-Path -LiteralPath $Executable).Path
$root = Join-Path (Split-Path $PSScriptRoot) ".scratch\windows-$Run"
if (Test-Path -LiteralPath $root) { throw "Choose an unused output folder. Already exists $root" }
$null = New-Item -ItemType Directory -Path $root
$env:TEAMY_MESH_HOME = Join-Path $root 'synthetic profile'
$script:count = 0
$script:inspectWorker = $false
$script:owners = [Collections.Generic.List[string]]::new()

function Invoke-Mesh([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $value = & $Executable --output-format json @Arguments
    if ($LASTEXITCODE) { throw "Mesh exited with $LASTEXITCODE for $Arguments" }
    $value | ConvertFrom-Json -Depth 60
}
function Test-MeshRejection([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $null = & $Executable --output-format json @Arguments 2>&1
    if (!$LASTEXITCODE) { throw "Expected failure for $Arguments" }
}
function Save-MeshFrame([string]$Name) {
    $file = Join-Path $root "$Name.png"
    $win = Invoke-Mesh window capture --id $id --output $file
    if ($win.error) { throw $win.error }
    $header = [IO.File]::ReadAllBytes($file)
    if ($header.Length -lt 2048 -or [Text.Encoding]::ASCII.GetString($header,1,3) -ne 'PNG') { throw "Invalid PNG $file" }
    $width = [Net.IPAddress]::NetworkToHostOrder([BitConverter]::ToInt32($header,16))
    $height = [Net.IPAddress]::NetworkToHostOrder([BitConverter]::ToInt32($header,20))
    $size = $win.geometry
    if ($width -ne [Math]::Round($size.width * $size.scale) -or $height -ne [Math]::Round($size.height * $size.scale)) {
        throw "Unexpected framebuffer $width x $height"
    }
    $script:count++
    Write-Host "$Name    $width x $height"
}
try {
    $a = Invoke-Mesh window open --headless --demo
    $script:owners.Add($a.id)
    $id = $a.id
    if (!$a.headless -or $a.visible -or $a.inspection.triangles -ne 20000) { throw 'Wrong demonstration asset or visibility' }
    $tab = $a.state.studio.tabs[0]
    Save-MeshFrame studio
    $null = Invoke-Mesh studio view --window $id --yaw 90 --pitch 18 --shading clay
    $null = Invoke-Mesh window resize --id $id --width 960 --height 640 --scale 1.25
    Save-MeshFrame tablet
    $null = Invoke-Mesh studio navigate --window $id --page topology
    Save-MeshFrame topology
    $null = Invoke-Mesh studio navigate --window $id --page textures
    Save-MeshFrame textures
    $prev = Invoke-Mesh studio back --window $id
    if ($prev.studio.tabs[0].page -ne 'topology') { throw 'Back navigation lost resource history' }
    $null = Invoke-Mesh studio forward --window $id
    $null = Invoke-Mesh window resize --id $id --width 720 --height 560 --scale 1.5
    $null = Invoke-Mesh studio navigate --window $id --page input
    $null = Invoke-Mesh studio settings --window $id --variant stock --exporter voyager --seed 2147483647 --texture 4096
    Save-MeshFrame input
    $null = Invoke-Mesh studio view --window $id --yaw 355 --zoom 1.06 --shading wireframe
    $null = Invoke-Mesh studio navigate --window $id --page viewport
    Save-MeshFrame wireframe
    $null = Invoke-Mesh window resize --id $id --width 480 --height 360 --scale 2
    $null = Invoke-Mesh studio view --window $id --yaw 0 --zoom 1 --shading albedo
    Save-MeshFrame compact
    $null = Invoke-Mesh studio navigate --window $id --page input
    Save-MeshFrame compact-input
    $null = Invoke-Mesh studio navigate --window $id --page setup
    Save-MeshFrame compact-setup
    if ($Admission) {
        $estimate=Invoke-Mesh studio admission --window $id
        if ($estimate.notice -notlike 'GPU check *stock / voyager*' -or $estimate.worker.running) { throw 'Check GPU changed the worker or checked the wrong selection' }
        Save-MeshFrame compact-admission
    }
    $setup = Invoke-Mesh studio config --window $id --validate
    if ($setup.setup.weight_issue -or $setup.setup.variant -ne 'stock') { throw 'Failed to validate stock files' }
    Test-MeshRejection studio config --window $id --machine '-bad'
    Test-MeshRejection studio config --window $id --machine 'duplicate' --reset
    $config = Invoke-Mesh studio config --window $id --machine synthetic-wsl
    if ($config.setup.config.machine -ne 'synthetic-wsl') { throw 'Connection selection did not stick' }
    $null = Invoke-Mesh studio config --window $id --default-machine
    $null = Invoke-Mesh studio config --window $id --dino $setup.setup.config.dino
    $null = Invoke-Mesh studio config --window $id --weights $setup.setup.config.weights
    $null = Invoke-Mesh studio config --window $id --reset
    $null = Invoke-Mesh studio navigate --window $id --page jobs
    Save-MeshFrame compact-jobs
    $null = Invoke-Mesh studio new --window $id
    Save-MeshFrame compact-new
    $b = Invoke-Mesh window open --headless --width 1280 --height 800
    $script:owners.Add($b.id)
    $list = @(Invoke-Mesh window list)
    if ($list.Count -ne 2 -or $list.id -notcontains $id -or $list.id -notcontains $b.id) { throw 'Independent windows not listed' }
    $id = $b.id
    Save-MeshFrame empty
    $null = Invoke-Mesh studio navigate --window $id --page setup
    Save-MeshFrame setup
    $null = Invoke-Mesh studio navigate --window $id --page viewport
    $null = Invoke-Mesh studio settings --window $id --seed 2147483647
    $preset = Invoke-Mesh studio settings --window $id --next-seed --preset preview
    if ($preset.studio.tabs[0].settings.seed -ne 0 -or $preset.studio.tabs[0].settings.triangles -ne 32000) { throw 'Preset and seed advance failed' }
    $null = Invoke-Mesh studio view --window $id --zoom 1.4 --pan-x 0.04
    $fit = Invoke-Mesh studio view --window $id --fit
    if ($fit.studio.tabs[0].camera.zoom -ne 1 -or $fit.studio.tabs[0].camera.pan_x -ne 0) { throw 'Fit failed' }
    $null = Invoke-Mesh studio open --window $id --image $tab.resource.image --glb $tab.resource.glb
    $copy = Invoke-Mesh studio open --window $id --image $tab.resource.image --glb $tab.resource.glb --duplicate
    if ($copy.studio.tabs.Count -ne 2) { throw 'Duplicate failed' }
    $null = Invoke-Mesh studio select --window $id --tab $copy.studio.tabs[0].id
    $null = Invoke-Mesh studio close-tab --window $id --tab $copy.studio.tabs[1].id
    $null = Invoke-Mesh studio folder --window $id --output $root
    $null = Invoke-Mesh studio image --window $id --image $tab.resource.image
    Save-MeshFrame image
    $null = Invoke-Mesh studio open --window $id --glb $tab.resource.glb
    $out = Join-Path $root 'export.glb'
    $null = Invoke-Mesh studio export --window $id --output $out
    if ((Get-FileHash $out).Hash -ne (Get-FileHash $tab.resource.glb).Hash) { throw 'Export hash mismatch' }
    $null = Invoke-Mesh studio export --window $id --part base-color --output (Join-Path $root 'color.png')
    Test-MeshRejection studio export --window $id --output $out
    Test-MeshRejection window capture --id $id --output (Join-Path $root 'empty.png')
    Test-MeshRejection window show --id $id
    Test-MeshRejection window hide --id $id
    Test-MeshRejection studio new --window $id --revision 0
    $worker = Invoke-Mesh worker start --backend inspect --capacity 2
    $script:inspectWorker = $true
    if ($worker.loaded -or $worker.backend -ne 'inspect') { throw 'Expected a native CPU inspection worker' }
    $job = Invoke-Mesh job submit --glb $tab.resource.glb --output $root
    $deadline = [DateTime]::UtcNow.AddSeconds(25)
    do {
        $job = Invoke-Mesh job status --id $job.id
        if ($job.state -in 'succeeded','failed','partial','cancelled') { break }
        if ([DateTime]::UtcNow -gt $deadline) { throw 'Inspection timed out' }
        Start-Sleep -Milliseconds 100
    } while ($true)
    if ($job.state -ne 'succeeded') { throw "Inspection failed $($job.error.message)" }
    $null = Invoke-Mesh studio navigate --window $id --page jobs
    Save-MeshFrame revisions
    $opened = Invoke-Mesh studio job --window $id --id $job.id
    $revision = $opened.studio.tabs[$opened.studio.active]
    if ($revision.resource.glb -ceq $job.result.path -or $revision.resource.job -ne $job.id) { throw 'Expected a retained job resource' }
    Save-MeshFrame revision
    # Run through both selectors and keep the chosen peer pinned to its bytes.
    $matching = Invoke-Mesh studio compare --window $id --tab $opened.studio.tabs[1].id
    $pair = Invoke-Mesh window snapshot --id $id
    if (!$matching.studio.tabs[$matching.studio.active].comparison -or
        $pair.comparison.silhouette_iou -ne 1 -or $pair.comparison.mean_rgb_error -ne 0 -or
        $pair.comparison.different_pixels -ne 0) { throw 'Equal tab did not compare exactly' }
    $null = Invoke-Mesh studio compare --window $id --clear
    $null = Invoke-Mesh studio open --window $id --demo
    $target = Invoke-Mesh studio compare --window $id --job $job.id --split 0
    $selected = $target.studio.tabs[$target.studio.active]
    if ($selected.page -ne 'compare' -or $selected.comparison.job -ne $job.id -or
        $selected.comparison.split -ne 0 -or $selected.comparison.sha256 -ne $job.result.sha256) {
        throw 'Failed to pin the job comparison'
    }
    $null = Invoke-Mesh studio compare --window $id --clear
    $null = Invoke-Mesh studio navigate --window $id --page compare
    Save-MeshFrame compare-empty
    $candidate = (Resolve-Path (Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/turbo-hybrid-02/run-03/model.glb')).Path
    $expected = '40028bd4f3ef9738a1698c41c6eed0f60c30c6211c98d59017de08685c3082b4'
    if ($VolumeRun) {
        $native = Join-Path (Split-Path $PSScriptRoot) ".scratch/native-worker-$VolumeRun"
        $receipt = Join-Path $native 'job.json'
        if (Test-Path -LiteralPath $receipt -PathType Leaf) {
            $record = Get-Content -Raw -LiteralPath $receipt | ConvertFrom-Json -Depth 60
            $knownOutputs = @(
                'e29b801c486aef226eeaa5ed31b5bf37e27b15bbbdcc70efef88b0200111d6a7'
                'e467aef2538d3fa61cb52ece069a28d287b5f80ef137c72a43d2b13221a09ea0'
            )
            if ($record.state -eq 'succeeded' -and $record.id -cmatch '^[0-9a-f]{32}$' -and
                $record.result.sha256 -in $knownOutputs) {
                $candidate = Join-Path $native "published/$($record.id)/model.glb"
                $expected = $record.result.sha256
            }
        }
    }
    if ((Get-FileHash -LiteralPath $candidate).Hash -ne $expected) { throw 'Unknown comparison fixture' }
    $null = Invoke-Mesh studio view --window $id --yaw 0 --pitch 14 --shading diffuse
    $current = Invoke-Mesh studio compare --window $id --glb $candidate --split 53
    $pair = Invoke-Mesh window snapshot --id $id
    $stats = $pair.comparison
    if ($current.studio.tabs[$current.studio.active].comparison.sha256 -ne $expected -or
        $stats.shared_pixels -lt 1000 -or $stats.different_pixels -eq 0 -or
        $stats.silhouette_iou -lt 0.97 -or $stats.mean_rgb_error -le 0) { throw 'Wrong comparison metrics' }
    $stats | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'comparison.json') -Encoding utf8NoBOM
    Save-MeshFrame compare
    $still = Join-Path $root 'split.png'
    $flat = Invoke-Mesh preview --glb $tab.resource.glb --compare $candidate --split 53 --yaw 0 --pitch 14 --shading diffuse --output $still
    if ($flat.split -ne 53 -or ($stats | ConvertTo-Json -Compress) -ne ($flat.comparison | ConvertTo-Json -Compress)) {
        throw 'CLI and live projection metrics differ'
    }
    $null = Invoke-Mesh studio compare --window $id --split 100
    $moved = Invoke-Mesh window snapshot --id $id
    if (($stats|ConvertTo-Json -Compress) -ne ($moved.comparison|ConvertTo-Json -Compress)) {
        throw 'Divider changed measured geometry'
    }
    Test-MeshRejection studio compare --window $id --split 101
    Test-MeshRejection studio compare --window $id --tab $revision.id --job $job.id
    Test-MeshRejection studio compare --window $id --clear --split 50
    Test-MeshRejection studio compare --window $id --glb $tab.resource.image
    Test-MeshRejection preview --glb $tab.resource.glb --compare $candidate --output $still
    $previous = Invoke-Mesh window snapshot --id $id
    if ($previous.state.studio.revision -ne $moved.state.studio.revision -or
        $previous.comparison.shared_pixels -ne $stats.shared_pixels) { throw 'Rejected comparison displaced the earlier view' }
    $null = Invoke-Mesh studio compare --window $id --split 32
    $null = Invoke-Mesh studio view --window $id --yaw 76 --pitch 21 --zoom 1.03 --shading normals
    $null = Invoke-Mesh window resize --id $id --width 960 --height 640 --scale 1.25
    Save-MeshFrame compare-side
    $rotated = Invoke-Mesh window snapshot --id $id
    if ($rotated.comparison.shared_pixels -eq $stats.shared_pixels -or
        $rotated.state.studio.tabs[$rotated.state.studio.active].comparison.split -ne 32) { throw 'The linked camera did not update' }
    $null = Invoke-Mesh studio view --window $id --yaw 0 --pitch 14 --zoom 1 --shading diffuse
    $null = Invoke-Mesh studio compare --window $id --split 50
    $null = Invoke-Mesh window resize --id $id --width 480 --height 360 --scale 2
    Save-MeshFrame compare-compact
    $null = Invoke-Mesh studio back --window $id
    if ((Invoke-Mesh window snapshot --id $id).comparison) {throw 'Stale hidden comparison'}
    $null = Invoke-Mesh studio forward --window $id
    if ((Invoke-Mesh window snapshot --id $id).comparison.shared_pixels -ne $stats.shared_pixels) {throw 'Comparison lost in history'}
    $null = Invoke-Mesh studio compare --window $id --clear
    $single = Invoke-Mesh window snapshot --id $id
    if ($single.comparison -or $single.inspection.triangles -ne 20000 -or
        $single.state.studio.tabs[$single.state.studio.active].comparison) {throw 'Clear removed the wrong model'}
    $null = Invoke-Mesh window resize --id $id --width 1280 --height 800 --scale 1
    $null = Invoke-Mesh studio navigate --window $id --page setup
    Test-MeshRejection studio config --window $id --reset
    $null = Invoke-Mesh worker stop
    $script:inspectWorker = $false
    $other = Invoke-Mesh window snapshot --id $a.id
    if ($other.state.studio.tabs.Count -ne 2 -or $other.state.studio.tabs[0].settings.seed -ne 2147483647) { throw 'Window crossed state boundary' }
    if ($VolumeRun) {
        $data = Join-Path (Split-Path $PSScriptRoot) ".scratch/native-worker-$VolumeRun/probes"
        $known = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw | ConvertFrom-Json
        $coarse = Join-Path $data 'occupancy-32.u8'
        $fine = Join-Path $data 'decode-Cascade/occupancy-64.u8'
        if ((Get-FileHash -LiteralPath $coarse).Hash -ne $known.grid32.sha256 -or
            (Get-FileHash -LiteralPath $fine).Hash -ne $known.grid64.sha256) {
            throw 'Use the verified synthetic caddy grids'
        }
        $grid = Invoke-Mesh window open --headless --volume $coarse --image $tab.resource.image
        $id = $grid.id
        $script:owners.Add($id)
        if ($grid.visible -or $grid.inspection -or $grid.volume.side -ne 32 -or
            $grid.volume.occupied -ne $known.grid32.count -or $grid.volume.sha256 -ne $known.grid32.sha256) {
            throw 'Wrong coarse occupancy grid'
        }
        Save-MeshFrame grid32
        $null = Invoke-Mesh studio open --window $id --glb $tab.resource.glb --volume $fine --image $tab.resource.image
        $null = Invoke-Mesh studio navigate --window $id --page volume
        $null = Invoke-Mesh studio view --window $id --yaw 24 --pitch 17
        $now = Invoke-Mesh window snapshot --id $id
        if ($now.inspection -or $now.volume.side -ne 64 -or $now.volume.occupied -ne $known.grid64.count -or
            $now.volume.sha256 -ne $known.grid64.sha256) { throw 'Wrong fine occupancy grid' }
        $notModel = Join-Path $root 'grid.glb'
        Test-MeshRejection studio export --window $id --output $notModel
        if (Test-Path -LiteralPath $notModel) { throw 'An intermediate volume was exported as a model' }
        $null = Invoke-Mesh studio refresh --window $id
        $null = Invoke-Mesh window resize --id $id --width 960 --height 640 --scale 1.25
        Save-MeshFrame grid64
        $null = Invoke-Mesh window resize --id $id --width 480 --height 360 --scale 2
        $null = Invoke-Mesh studio view --window $id --yaw 90 --pitch 8 --shading normals
        Save-MeshFrame grid-compact
        $null = Invoke-Mesh studio back --window $id
        $finalView = Invoke-Mesh window snapshot --id $id
        if ($finalView.volume -or $finalView.inspection.triangles -ne 20000) { throw 'Back did not restore GLB inspection' }
        $null = Invoke-Mesh studio forward --window $id
        $currentGrid = Invoke-Mesh window snapshot --id $id
        if ($currentGrid.inspection -or $currentGrid.volume.side -ne 64) { throw 'Forward did not restore the selected grid' }
        $still = Join-Path $root 'cells.png'
        $null = Invoke-Mesh preview --volume $fine --yaw 31 --width 680 --height 680 --output $still
        Test-MeshRejection preview --volume $coarse --output $still
        Test-MeshRejection preview --volume $fine --glb $tab.resource.glb --output (Join-Path $root 'ambiguous.png')
        if ((Invoke-Mesh worker status).running) { throw 'A grid view started a worker' }
    }
    Write-Host "Captured $script:count headless frames in $root"
} finally {
    try {
        if ($script:inspectWorker) { $null = Invoke-Mesh worker stop }
        foreach ($owner in $script:owners) {
            if ((@(Invoke-Mesh window list) | Where-Object { $_.id -eq $owner })) { $null = Invoke-Mesh window close --id $owner }
        }
        $deadline = [DateTime]::UtcNow.AddSeconds(10)
        while (@(Invoke-Mesh window list).Count -gt 0) {
            if ([DateTime]::UtcNow -gt $deadline) { throw "A headless owner did not exit. Check $root" }
            Start-Sleep -Milliseconds 100
        }
        foreach ($owner in $script:owners) { Test-MeshRejection window snapshot --id $owner }
    } finally {
        $env:TEAMY_MESH_HOME = $oldHome
    }
}
