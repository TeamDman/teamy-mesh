#Requires -Version 7.4
# Opaque synthetic artwork, public CLI and a private headless owner.
# -Bottle draws a shaded flask. -Tall selects the narrow version of the caddy.
# -Generate uses a guarded session with Solid + PEC. -CheckGridLimit checks
# the caddy's coarse rejection or the tall caddy's fine rejection.
[CmdletBinding(DefaultParameterSetName='Generation')]
param(
    [string]$Executable,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput,
    [switch]$Tall,
    [Parameter(ParameterSetName='Generation')][switch]$Bottle,
    [Parameter(ParameterSetName='Generation')][switch]$Generate,
    [Parameter(ParameterSetName='Limit')][switch]$CheckGridLimit,
    [ValidateRange(0,2147483647)][int]$Seed=42
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
if ($CheckGridLimit -and $Seed -ne 42) {throw 'Use seed 42 for the negative controls'}
if ($Bottle -and $Tall) {throw 'Choose one drawing'}
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
$folder=(New-Item -ItemType Directory -Path (Join-Path $base "cutout-$Run")).FullName
$name=if ($Bottle) {'bottle'} else {'caddy'}
$inputFile=Join-Path $folder "$name on a solid background.png"
$prepared=Join-Path $folder "$name transparent.png"
$homeBefore=$env:TEAMY_MESH_HOME
$id=$null

function Invoke-MeshCutout([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $json=& $Executable --output-format json @Arguments
    if ($LASTEXITCODE) {throw "Failed $Arguments"}
    $json | ConvertFrom-Json -Depth 64
}
function Assert-MeshCutoutRejected([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $null=& $Executable --output-format json @Arguments 2>&1
    if (!$LASTEXITCODE) {throw "Expected rejection of $Arguments"}
}
function Save-MeshCutoutFrame([string]$Label) {
    $file=Join-Path $folder "$Label.png"
    $window=Invoke-MeshCutout window capture --id $id --output $file
    if ($window.error -or $window.visible -or !$window.headless) {throw "Invalid window $Label"}
    if ($Label -ceq 'ready' -and (!$window.state.worker.running -or
        $window.state.worker.backend -cne 'native-cuda-session' -or $window.state.worker.generation -ne $owner.generation)) {
        throw 'The current window did not observe its external CUDA worker'
    }
    $png=[Drawing.Image]::FromFile($file)
    try {
        if ($png.Width -ne [math]::Round($window.geometry.width*$window.geometry.scale) -or
            $png.Height -ne [math]::Round($window.geometry.height*$window.geometry.scale)) {
            throw "Invalid framebuffer at $Label"
        }
        Write-Host "$Label    $($png.Width) x $($png.Height)"
    } finally { $png.Dispose() }
}

# Explicit opt-in only. Use the synthetic artwork drawn in this test, its
# saved input tab and this private profile. No external capture or probe.
function Test-MeshCutoutGeneration([string]$Tab,[string]$Digest) {
    $expected=if ($Bottle) {
        'EB10770E7E18BB3EABFCE65A4DA5E69C8137CB2771D968D88B76F43AF404B988'
    } elseif ($Tall) {
        'D377C68F9369B2917F0785FA9EF9C169401434EE05D83D5BD9E5180722E94E7D'
    } else {
        '0877FC898B2EFD9325079C74FB9425FE0039314BE13A4C5343623EC78FF9E9AD'
    }
    if (!$Tab -or $Digest -cne $expected -or
        (Get-FileHash -LiteralPath $prepared).Hash -cne $Digest) {throw 'Expected the saved synthetic cutout'}
    $null=Invoke-MeshCutout studio select --window $id --tab $Tab
    $publish=Join-Path $folder 'published'
    $null=Invoke-MeshCutout studio folder --window $id --output $publish
    $null=Invoke-MeshCutout studio navigate --window $id --page input
    $options=Invoke-MeshCutout studio settings --window $id --variant turbo --preset iterate --seed $Seed --exporter rust --surface-preset solid --uv-mode pec
    $tabState=$options.studio.tabs[$options.studio.active]
    if ($tabState.resource.image -ne $prepared -or $tabState.settings.seed -ne $Seed -or
        $tabState.settings.contour -cne 'solid' -or $tabState.settings.uv_mode -cne 'pec') {throw 'Lost cutout preset'}
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    $null=& (Join-Path $PSScriptRoot 'Assert-MeshCudaAdmission.ps1') -Executable $Executable -Stage pipeline
    $owner=Invoke-MeshCutout worker start --backend native-cuda-session --capacity 1 --idle-seconds 30
    if (!$owner.running -or !$owner.generation) {throw 'Could not start the private worker'}
    $jobId=$null
    $done=$false
    try {
        Save-MeshCutoutFrame 'ready'
        $submitted=Invoke-MeshCutout studio generate --window $id
        $jobId=$submitted.studio.tabs[$submitted.studio.active].resource.job
        if (!$jobId) {throw 'No cutout job'}
        $limit=[datetime]::UtcNow.AddMinutes(12)
        $seen=-1
        do {
            $job=Invoke-MeshCutout job progress --id $jobId
            $done=$job.state -in 'failed','succeeded','partial','cancelled'
            if ($job.gpu_stages.Count -ne $seen) {
                $seen=$job.gpu_stages.Count
                Write-Host ("Cutout   {0} ms   {1}/9 GPU passes complete   {2}" -f $job.elapsed_ms,$seen,$job.stage)
                & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
                & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
            }
            if (!$done) {
                if ([datetime]::UtcNow -gt $limit) {throw 'Cutout generation timed out'}
                Start-Sleep -Milliseconds 540
            }
        } until ($done)
        $job|ConvertTo-Json -Depth 64|Set-Content -LiteralPath (Join-Path $folder 'generation.json') -Encoding utf8NoBOM
        if ($CheckGridLimit) {
            $bounds=if ($Tall) {
                @{Stage='shape1024';Cells=13854;Limit=13422;Side=64;Stages='Dino,Structure,DecodeStructure,Shape512,DecodeCascade'
                    Digest='4ff0a65ecd2f87e0c72576677dd19ccfcc98caef4babb79b91693e4026582efe'}
            } else {
                @{Stage='shape512';Cells=5286;Limit=3269;Side=32;Stages='Dino,Structure,DecodeStructure'
                    Digest='32c90d7e985d9bbc4154e06107faf4d3155e17a0b58e3da2e8e98200c0ceb921'}
            }
            if ($job.state -cne 'failed' -or $job.result -or $job.error.retryable -or
                $job.error.code -cne 'grid_limit' -or $job.error.grid_limit.stage -cne $bounds.Stage -or
                $job.error.grid_limit.occupied -ne $bounds.Cells -or $job.error.grid_limit.limit -ne $bounds.Limit -or
                $job.volume.side -ne $bounds.Side -or $job.volume.occupied -ne $bounds.Cells -or
                $job.volume.sha256 -cne $bounds.Digest -or ($job.gpu_stages.stage -join ',') -cne $bounds.Stages -or
                (Test-Path -LiteralPath $publish)) {
                throw "Expected the verified grid rejection before $($bounds.Stage)"
            }
            $null=Invoke-MeshCutout studio job --window $id --id $jobId
            $null=Invoke-MeshCutout studio navigate --window $id --page volume
            Save-MeshCutoutFrame 'limited-grid'
            $null=Invoke-MeshCutout studio navigate --window $id --page viewport
            Save-MeshCutoutFrame 'limited-job'
            $null=Invoke-MeshCutout window resize --id $id --width 480 --height 360 --scale 2
            Save-MeshCutoutFrame 'limited-compact'
            $changed=Invoke-MeshCutout studio image --window $id --image $prepared
            $inputTab=$changed.studio.tabs[$changed.studio.active]
            if ($inputTab.resource.job -or $inputTab.resource.image -ne $prepared -or
                (Invoke-MeshCutout job status --id $jobId).state -cne 'failed' -or (Test-Path -LiteralPath $publish)) {
                throw 'A replacement input must leave the failed job unchanged'
            }
            Write-Host "Checked the $($bounds.Stage) limit. $($job.error.message)"
            return
        }
        if ($job.state -cne 'succeeded') {throw "Cutout generation $($job.state). $($job.error)"}
        $result=Invoke-MeshCutout job result --id $jobId
        if ($result.backend -cne 'native-cuda-session' -or $result.reused_decode -or $result.gpu_stages.Count -ne 9 -or
            $result.postprocess.contour -cne 'solid' -or $result.postprocess.material_sampling -cne 'volume' -or
            $job.settings.uv_mode -cne 'pec' -or $result.gpu_stages[0].session_pid -lt 1 -or
            @($result.gpu_stages.session_pid|Sort-Object -Unique).Count -ne 1) {
            throw 'Unexpected cutout session or recipe'
        }
        foreach($stage in $result.gpu_stages) {
            & (Join-Path $PSScriptRoot 'Assert-MeshCudaReport.ps1') -Device $stage -RequireLimit
        }
        & (Join-Path $PSScriptRoot 'Assert-MeshFlowTransfers.ps1') -Measurements $result.gpu_stages
        & (Join-Path $PSScriptRoot 'Assert-MeshExportTiming.ps1') -Timing $result.export_timing -StageSeconds $result.stage_seconds.'native GLB export'
        $inspection=Invoke-MeshCutout inspect --glb $result.path --overlaps
        $file=if ($inspection.review.Count) {'review.glb'} else {'model.glb'}
        if ($result.path -ine (Join-Path $publish $jobId $file) -or (Get-FileHash -LiteralPath $result.path).Hash -ne $result.sha256 -or
            ($inspection.review -join ',') -cne ($result.review -join ',') -or $inspection.embedded_maps.Count -ne 2 -or
            !$inspection.overlaps.geometry.complete -or !$inspection.overlaps.uv.complete -or
            $inspection.triangles -lt 1 -or $inspection.triangles -gt $job.settings.triangles) {throw 'Generated cutout audit mismatch'}
        $null=Invoke-MeshCutout studio job --window $id --id $jobId
        $null=Invoke-MeshCutout studio navigate --window $id --page viewport
        Save-MeshCutoutFrame 'model'
        if ($Bottle -and $Seed -eq 42) {
            $null=Invoke-MeshCutout studio view --window $id --yaw 300 --pitch 5 --shading diffuse
            Save-MeshCutoutFrame 'emblem'
        }
        $null=Invoke-MeshCutout studio view --window $id --yaw 115 --pitch 12 --shading studio
        Save-MeshCutoutFrame 'side'
        $indexed=Join-Path $folder 'indexed.glb'
        $null=Invoke-MeshCutout studio export --window $id --part indexed --output $indexed
        $reopened=Invoke-MeshCutout inspect --glb $indexed --overlaps
        if ($reopened.triangles -ne $inspection.triangles -or $reopened.embedded_maps.Count -ne 2 -or
            !$reopened.overlaps.geometry.complete -or !$reopened.overlaps.uv.complete -or
            ($reopened.review -join ',') -cne ($inspection.review -join ',') -or
            (Get-FileHash -LiteralPath $prepared).Hash -cne $Digest) {throw 'Indexed cutout export mismatch'}
        $indexedHash=(Get-FileHash -LiteralPath $indexed).Hash
        if ($Bottle -and $Seed -eq 42) {
            $coarse=Join-Path $env:TEAMY_MESH_HOME "jobs/$jobId/occupancy-32.u8"
            if ((Get-FileHash -LiteralPath $coarse).Hash -cne '113450B455C658406A932F5134B6500579CEC1A49AF774AE16B23E655282827E' -or
                $job.volume.side -ne 64 -or $job.volume.occupied -ne 7656 -or
                $job.volume.sha256 -cne 'e5254d9513f09bc5be55e8c3699a295f90d565c3338fd6de4befa8f02086c254' -or
                $result.sha256 -cne 'f06958ee5cd8c23dd2ee8a39d06c2b6f59eb0b4f1296213cdd86157d39af608f' -or
                $indexedHash -cne '28C3F9FDECFA71A3DC60BA2E344D48B8D96D985BD623BDB29D66C50A37B6FA34' -or
                $reopened.review.Count -or $reopened.components -ne 1 -or $reopened.triangles -ne 20000 -or
                $reopened.vertices -ne 11548 -or $reopened.welded_vertices -ne 10002 -or
                ($reopened.texture_size -join 'x') -cne '1024x1024') {
                throw 'The seed-42 bottle differs from its native baseline. Review the saved grid and GLBs.'
            }
        }
        $null=Invoke-MeshCutout studio navigate --window $id --page topology
        Save-MeshCutoutFrame 'topology'
        [pscustomobject]@{Source=$Digest;Seed=$Seed;Job=$jobId;Triangles=$inspection.triangles;Review=$inspection.review
            DurationMs=$job.elapsed_ms;Path=$indexed;Sha256=$indexedHash}
    } finally {
        $current=Invoke-MeshCutout worker status
        if ($current.running -and $current.generation -eq $owner.generation) {
            try {
                if ($jobId -and !$done) {$null=Invoke-MeshCutout job cancel --id $jobId}
            } finally {
                $closed=Invoke-MeshCutout worker stop
                if ($closed.running -or $closed.reason -or $closed.generation -ne $owner.generation) {throw 'Cutout worker did not retire cleanly'}
            }
        } else {throw 'Cutout worker ownership changed'}
    }
}

# Draw an independent opaque product illustration with an antialiased contour,
# highlights and a recess. No cached example or user image is needed.
function Add-MeshBottleFixture([Drawing.Graphics]$Drawing) {
    $body=[Drawing.Drawing2D.GraphicsPath]::new()
    $drop=[Drawing.Drawing2D.GraphicsPath]::new()
    $coat=[Drawing.Drawing2D.LinearGradientBrush]::new([Drawing.Rectangle]::new(177,40,126,402),
        [Drawing.Color]::Teal,[Drawing.Color]::MidnightBlue,[Drawing.Drawing2D.LinearGradientMode]::Horizontal)
    $metal=[Drawing.Drawing2D.LinearGradientBrush]::new([Drawing.Rectangle]::new(194,39,92,100),
        [Drawing.Color]::Orange,[Drawing.Color]::Goldenrod,[Drawing.Drawing2D.LinearGradientMode]::Horizontal)
    $light=[Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(255,229,163))
    $shade=[Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(16,42,61))
    $accent=[Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(177,244,220))
    try {
        $blend=[Drawing.Drawing2D.ColorBlend]::new(6)
        $blend.Colors=[Drawing.Color[]]@('103D50','176879','41979B','166574','0A344D','195164'|ForEach-Object {
            [Drawing.ColorTranslator]::FromHtml("#$_")
        })
        $blend.Positions=[single[]]@(0,0.09,0.26,0.49,0.87,1)
        $coat.InterpolationColors=$blend
        $blend.Colors=[Drawing.Color[]]@('AB5E26','DB8E29','FFDD87','F6BD55','A1531B','EFB244'|ForEach-Object {
            [Drawing.ColorTranslator]::FromHtml("#$_")
        })
        $metal.InterpolationColors=$blend
        $body.AddLine(204,81,204,111)
        $body.AddBezier(204,111,204,135,179,134,179,166)
        $body.AddLine(179,166,179,416)
        $body.AddBezier(179,416,179,445,301,445,301,416)
        $body.AddLine(301,416,301,166)
        $body.AddBezier(301,166,301,134,276,135,276,111)
        $body.AddLine(276,111,276,81)
        $body.CloseFigure()
        $Drawing.FillPath($coat,$body)
        $Drawing.FillEllipse($shade,204,88,72,20)
        $Drawing.FillRectangle($metal,196,52,88,39)
        $Drawing.FillEllipse($metal,196,80,88,22)
        $Drawing.FillEllipse($light,196,41,88,22)
        $Drawing.FillEllipse($metal,201,45,78,15)
        $Drawing.FillEllipse($light,204,46,72,12)
        $drop.AddBezier(240,221,234,243,212,253,212,274)
        $drop.AddBezier(212,274,212,311,268,311,268,274)
        $drop.AddBezier(268,274,268,253,246,243,240,221)
        $drop.CloseFigure()
        $Drawing.FillPath($accent,$drop)
        $Drawing.FillEllipse($coat,226,267,28,24)
    } finally {
        foreach ($item in $body,$drop,$coat,$metal,$light,$shade,$accent) { $item.Dispose() }
    }
}

Add-Type -AssemblyName System.Drawing
$canvas=[Drawing.Bitmap]::new(480,480,[Drawing.Imaging.PixelFormat]::Format24bppRgb)
$paint=[Drawing.Graphics]::FromImage($canvas)
$brushes=@('FFF4DA','175863','1A7578','F4B747','DF523D','29724F') | ForEach-Object {
    [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml("#$_"))
}
try {
    $paint.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $paint.Clear($brushes[0].Color)
    if ($Bottle) {
        Add-MeshBottleFixture $paint
    } else {
        if ($Tall) {
            # Draw a second synthetic subject from the same primitives. This
            # does not resize or alter the pixels of the wide negative control.
            $paint.TranslateTransform(240,0)
            $paint.ScaleTransform(0.54,1)
            $paint.TranslateTransform(-240,0)
        }
        $paint.FillRectangle($brushes[1],110,144,260,236)
        $paint.FillEllipse($brushes[1],110,335,260,87)
        $paint.FillEllipse($brushes[2],110,98,260,93)
        $paint.FillRectangle($brushes[3],106,108,268,30)
        $paint.FillEllipse($brushes[3],106,91,268,81)
        $paint.FillEllipse($brushes[4],102,67,276,92)
        $paint.FillEllipse($brushes[3],203,44,74,49)
        $paint.FillEllipse($brushes[3],159,201,162,161)
        $paint.FillEllipse($brushes[0],169,211,142,141)
        $paint.TranslateTransform(241,273)
        $paint.RotateTransform(35)
        $paint.FillEllipse($brushes[5],-19,-48,38,94)
        $paint.ResetTransform()
    }
    $canvas.Save($inputFile,[Drawing.Imaging.ImageFormat]::Png)
} finally {
    $paint.Dispose()
    $canvas.Dispose()
    foreach ($brush in $brushes) { $brush.Dispose() }
}
$digest=(Get-FileHash -LiteralPath $inputFile).Hash
try {
    $env:TEAMY_MESH_HOME=Join-Path $folder 'profile'
    $a=Invoke-MeshCutout window open --headless
    $id=$a.id
    if (!$a.headless -or $a.visible) {throw 'Unexpected window state'}
    Assert-MeshCutoutRejected prepare --image $inputFile
    $null=Invoke-MeshCutout studio navigate --window $id --page cutout
    Save-MeshCutoutFrame prompt
    $s=Invoke-MeshCutout studio cutout --window $id --image $inputFile
    $info=$s.studio.tabs[0].cutout.report
    if (!$info.usable -or $info.source_sha256 -ne $digest -or $info.removed_pixels -le 100000 -or
        $s.studio.tabs[0].resource.image -or $info.output -or (Test-Path -LiteralPath $prepared)) {
        throw 'Preview replaced the generation input, wrote a file or missed the background'
    }
    Save-MeshCutoutFrame preview
    $s=Invoke-MeshCutout studio cutout --window $id --corner bottom-right --tolerance 8 --feather 28
    $draft=$s.studio.tabs[0].cutout.report
    $check=Invoke-MeshCutout cutout --image $inputFile --corner bottom-right --tolerance 8 --feather 28
    if (($draft|ConvertTo-Json -Compress -Depth 10) -cne ($check|ConvertTo-Json -Compress -Depth 10)) {throw 'Studio and standalone cutout differ'}
    $null=Invoke-MeshCutout window resize --id $id --width 960 --height 640 --scale 1.25
    Save-MeshCutoutFrame tablet
    $null=Invoke-MeshCutout window resize --id $id --width 720 --height 560 --scale 1.5
    Save-MeshCutoutFrame small
    $null=Invoke-MeshCutout window resize --id $id --width 480 --height 360 --scale 2
    Save-MeshCutoutFrame compact
    Assert-MeshCutoutRejected studio cutout --window $id --clear --output $prepared
    Assert-MeshCutoutRejected studio cutout --window $id --output $inputFile
    $s=Invoke-MeshCutout studio cutout --window $id --output $prepared
    if ($s.studio.tabs.Count -ne 2 -or $s.studio.active -ne 1 -or $s.studio.tabs[1].resource.image -ne $prepared -or
        $s.studio.tabs[1].page -ne 'viewport') {throw 'Missing saved input tab'}
    $chosen=Invoke-MeshCutout prepare --image $prepared --resolution 512
    $null=Invoke-MeshCutout window resize --id $id --width 1280 --height 800 --scale 1
    Save-MeshCutoutFrame selected
    $saved=[Drawing.Bitmap]::new($prepared)
    try {
        if ($saved.GetPixel(0,0).A -ne 0 -or $saved.GetPixel(200,265).A -ne 255) {throw 'Incorrect outer or enclosed color'}
    } finally { $saved.Dispose() }
    $saveHash=(Get-FileHash -LiteralPath $prepared).Hash
    $null=Invoke-MeshCutout studio select --window $id --tab $s.studio.tabs[0].id
    Assert-MeshCutoutRejected studio cutout --window $id --output $prepared
    $changed=Invoke-MeshCutout studio cutout --window $id --clear
    if ($changed.studio.tabs[0].PSObject.Properties['cutout'] -and $changed.studio.tabs[0].cutout) {throw 'Draft not cleared'}
    if ((Get-FileHash -LiteralPath $inputFile).Hash -ne $digest -or (Get-FileHash -LiteralPath $prepared).Hash -ne $saveHash) {
        throw 'Clearing or rejected overwrite changed files'
    }
    if ((Invoke-MeshCutout worker status).running) {throw 'Cutout started a worker'}
    if ($Generate -or $CheckGridLimit) {Test-MeshCutoutGeneration -Tab $s.studio.tabs[1].id -Digest $saveHash}
    [pscustomobject]@{Image=$prepared;Sha256=$saveHash;Removed=$check.removed_pixels;Softened=$check.softened_pixels}
} finally {
    try {
        if ($id -and (@(Invoke-MeshCutout window list)|Where-Object {$_.id -eq $id})) {
            $null=Invoke-MeshCutout window close --id $id
            $deadline=[datetime]::UtcNow.AddSeconds(10)
            while (@(Invoke-MeshCutout window list).Count) {
                if ([datetime]::UtcNow -gt $deadline) {throw 'Private headless owner did not close'}
                Start-Sleep -Milliseconds 100
            }
        }
    } finally { $env:TEAMY_MESH_HOME=$homeBefore }
}
