#Requires -Version 7.4
# Verify the saved synthetic worker's two exports and all numeric outputs.
# A second run can be checked for exact identity without any live model.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$BaselineRun,
    [ValidateRange(0,2147483647)][int]$Seed=42,
    [switch]$TemporaryOutput,
    [switch]$BaselineTemporaryOutput
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
if (!$BaselineRun -and $BaselineTemporaryOutput) {throw 'Specify -BaselineRun for -BaselineTemporaryOutput'}
if ($BaselineRun -eq $WorkerRun) {throw 'Choose two different saved runs'}
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')

function Get-MeshReplayItem([string]$Relative, [long]$Maximum) {
    $parent=$directory
    $names=$Relative.Split('/')
    foreach ($name in $names) {
        if ($name -notmatch '^[a-zA-Z0-9_-]+(\.[a-zA-Z0-9_-]+)?$') {throw "Invalid component in $Relative"}
        $entry=Get-Item -LiteralPath (Join-Path $parent $name) -Force
        if ($entry.LinkType) {throw "Unexpected link in $Relative"}
        $parent=$entry.FullName
    }
    if ($entry.PSIsContainer -or $entry.Length -le 0 -or $entry.Length -gt $Maximum) {
        throw "Bad replay output size in $Relative"
    }
    return $entry
}

function Get-MeshReplayJson([string]$Relative) {
    $entry=Get-MeshReplayItem $Relative 1MB
    return Get-Content -LiteralPath $entry.FullName -Raw | ConvertFrom-Json -Depth 64
}

function Get-MeshReplayDigest([string]$Relative,[long]$Bytes=0,[string]$Digest,[string]$Key=$Relative) {
    $entry=Get-MeshReplayItem $Relative 128MB
    if ($Bytes -and $entry.Length -ne $Bytes) {throw "Unexpected number of bytes in $Relative"}
    $actual=(Get-FileHash -LiteralPath $entry.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($PSBoundParameters.ContainsKey('Digest') -and $Digest -cne $actual) {throw "Digest mismatch in $Relative"}
    $files.Add($Key,$actual)
    return $actual
}

function Read-MeshReplay([string]$Name, [bool]$Temporary) {
    $root=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$Temporary
    $run=Get-Item -LiteralPath (Join-Path $root "native-worker-$Name")
    if ($run.LinkType -or !$run.PSIsContainer) {throw 'Unexpected test directory'}
    $directory=$run.FullName
    $files=[ordered]@{}
    $settings=[ordered]@{}
    $backend=$null
    foreach ($which in 'job','revision') {
        $j=Get-MeshReplayJson "$which.json"
        $id=$j.id
        $revision=($which -eq 'revision')
        if ($j.provider -ne 'teamy-mesh' -or $j.state -ne 'succeeded' -or $j.capability -ne 'generate-mesh' -or
            $id -cnotmatch '^[0-9a-f]{32}$' -or $j.result.id -cne $id -or $j.backend -cne $j.result.backend -or
            $j.result.warm -ne $revision -or $j.result.reused_decode -ne $revision -or
            $j.settings.variant -ne 'turbo' -or $j.settings.seed -ne $Seed -or $j.settings.exporter -ne 'rust') {
            throw "Unexpected $which receipt"
        }
        if ($backend -and $backend -cne $j.backend) {throw 'The revision changed backends'}
        $backend=$j.backend
        if ($backend -ceq 'native-cuda-session') {
            if ($revision) {
                if ($j.gpu_stages.Count) {throw 'Unexpected device work for the cached revision'}
            } else {
                if ($j.gpu_stages.Count -ne 9 -or $j.gpu_stages[0].session_pid -lt 1 -or
                    @($j.gpu_stages|Where-Object {$_.session_pid -ne $j.gpu_stages[0].session_pid}).Count) {throw 'Missing single-session evidence'}
            }
        }
        # These are the exact defaults used before each optional field was serialized.
        $defaults=[ordered]@{postprocess='none';contour='tetrahedra';reduction='quadric';material_sampling='vertex';uv_mode='planar'}
        foreach ($key in $defaults.Keys) {
            if ($key -notin $j.settings.PSObject.Properties.Name) {
                $j.settings|Add-Member -MemberType NoteProperty -Name $key -Value $defaults[$key]
            }
        }
        $settings[$which]=[ordered]@{}
        foreach ($key in ($j.settings.PSObject.Properties.Name | Sort-Object)) {
            $settings[$which][$key]=$j.settings.$key
        }
        $file=if($j.result.review.Count){'review.glb'}else{'model.glb'}
        $null=Get-MeshReplayDigest "published/$id/$file" -Digest $j.result.sha256 -Key "$which.glb"
    }
    $low=Get-MeshReplayDigest 'probes/conditioning-512.f32' 4214784
    $high=Get-MeshReplayDigest 'probes/conditioning-1024.f32' 16797696
    $mask32=Get-MeshReplayDigest 'probes/occupancy-32.u8' 32768
    $mask64=Get-MeshReplayDigest 'probes/decode-Cascade/occupancy-64.u8' 262144
    $end=@{}
    foreach ($stage in 'Structure','Shape512','Shape1024','Texture') {
        $n=if ($stage -in 'Shape512','Shape1024'){4}else{12}
        $features=if ($stage -in 'Structure','Shape512'){$low}else{$high}
        $mask=if($stage -eq 'Structure'){$null}elseif($stage -eq 'Shape512'){$mask32}else{$mask64}
        $parent=if ($stage -eq 'Texture'){$end.Shape1024}else{$null}
        $stageSeed=[long]$Seed+[int]($stage -eq 'Texture')
        for ($i=1;$i -le $n;$i++) {
            $stem="probes/flow-$stage/step-{0:d2}" -f $i
            $row=Get-MeshReplayJson "$stem.json"
            if ($row.stage -ne $stage -or $row.variant -ne 'turbo' -or $row.completed -ne $i -or
                $row.tokens -lt 1 -or $row.tokens -gt 32768 -or $row.seed -ne $stageSeed -or
                $row.conditioning_sha256 -cne $features -or $row.occupancy_sha256 -cne $mask -or
                $row.shape_sha256 -cne $parent) {throw "Broken worker inputs at $stem"}
            $null=Get-MeshReplayDigest "$stem.json"
            $end[$stage]=Get-MeshReplayDigest "$stem.f32" (128*$row.tokens) $row.latent_sha256
        }
    }
    $guide=$null
    foreach ($stage in 'Cascade','Surface','Texture') {
        $base="probes/decode-$stage"
        $report=Get-MeshReplayJson "$base/decode.json"
        $sample=switch ($stage) { 'Cascade' {$end.Shape512} 'Surface' {$end.Shape1024} 'Texture' {$end.Texture} }
        $mask=if($stage -eq 'Cascade'){$mask32}else{$mask64}
        if ($report.target -ne $stage -or $report.latent_sha256 -cne $sample -or $report.occupancy_sha256 -cne $mask -or
            $report.weights.verified_sha256 -cne $report.weights.expected_sha256) {throw "Decoder inputs changed for $stage"}
        $settings[$stage]=@($report.precision,$report.weights.verified_sha256)
        if ($stage -eq 'Cascade') {
            if ($report.files.'occupancy-64.u8' -cne $mask64) {throw 'Cascade digest changed'}
        } elseif ($stage -eq 'Surface') {
            $guide=Get-MeshReplayDigest "$base/subdivisions.bin" -Digest $report.files.'subdivisions.bin'
            $null=Get-MeshReplayDigest "$base/vertices.f32" (12*$report.output_cells) $report.files.'vertices.f32'
            $null=Get-MeshReplayDigest "$base/triangles.u32" (12*$report.triangles) $report.files.'triangles.u32'
        } else {
            $null=Get-MeshReplayDigest "$base/materials.f32" (24*$report.output_cells) $report.files.'materials.f32'
        }
        if ($report.guide_sha256 -cne $guide) {throw "Guide digest changed in $stage"}
    }
    if ($files.Count -ne 74) {throw 'Incomplete worker comparison'}
    return [pscustomobject]@{Backend=$backend;Settings=$settings;Files=$files}
}

$actual=Read-MeshReplay $WorkerRun $TemporaryOutput.IsPresent
if ($BaselineRun) {
    $previous=Read-MeshReplay $BaselineRun $BaselineTemporaryOutput.IsPresent
    # Only context lifetime may differ between these two BF16 VAE engines.
    $v6='native-cuda-bf16-vae','native-cuda-session'
    $same=$actual.Backend -ceq $previous.Backend -or ($actual.Backend -cin $v6 -and $previous.Backend -cin $v6)
    if (!$same -or
        ($actual.Settings|ConvertTo-Json -Compress -Depth 12) -cne ($previous.Settings|ConvertTo-Json -Compress -Depth 12)) {
        throw 'Different worker settings, precision or weights'
    }
    foreach ($key in $actual.Files.Keys) {
        if ($actual.Files[$key] -cne $previous.Files[$key]) {throw "First byte digest mismatch in $key"}
    }
}
[pscustomobject]@{
    Worker=$WorkerRun;Baseline=$BaselineRun;Backend=$actual.Backend;CheckedFiles=$actual.Files.Count
    Model=$actual.Files.'job.glb';Revision=$actual.Files.'revision.glb'
}
