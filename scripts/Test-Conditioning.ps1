#Requires -Version 7.4
# Native CPU smoke + mathematical consistency. The reference is explicit opt-in only.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run,
    [string]$Root = (Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis'),
    [string]$Exe,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidateRange(0,1e20)][double]$MaxAbsoluteError = 0.001,
    [ValidateRange(0,1e20)][double]$MaxRmsError = 0.00005,
    [ValidateRange(-1,1)][double]$MinCosine = 0.999999,
    [switch]$TraceOnly,
    [switch]$SkipExplicit
)
$ErrorActionPreference = 'Stop'
if (!$Exe) { $Exe = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh-native }
. (Join-Path $PSScriptRoot 'Use-MeshTorch.ps1')
$exe = (Resolve-Path -LiteralPath $Exe).Path
if ($TraceOnly -and !$ReferenceMachine) { throw 'TraceOnly requires an already running rootless reference machine' }
$source = (Resolve-Path -LiteralPath (Join-Path $Root 'caddy-input/input.png')).Path
$expected = '5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9'
if ((Get-FileHash -LiteralPath $source).Hash -ne $expected) { throw 'Expected the archived synthetic tea caddy' }
$folder = (New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "../.scratch/conditioning-$Run")).FullName

function Assert-MeshComparison($Stats, [int]$Count, [string]$Mode) {
    if ($Stats.count -ne $Count -or $null -eq $Stats.cosine_similarity -or
        $Stats.max_absolute_error -gt $MaxAbsoluteError -or
        $Stats.root_mean_square_error -gt $MaxRmsError -or $Stats.cosine_similarity -lt $MinCosine) {
        throw "$Mode exceeds the requested numeric tolerances. See the receipts in $folder"
    }
}

function Invoke-MeshCpuReference {
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -Probe condition -Root $Root -Folder $folder -ReferenceMachine $ReferenceMachine -TraceOnly:$TraceOnly
    $packet = Join-Path $folder $(if ($TraceOnly) { 'trace.json' } else { 'reference.bin' })
    if ($TraceOnly) {
        $trace = Get-Content -LiteralPath $packet -Raw | ConvertFrom-Json -Depth 9
        if ($trace.probe.output.values.Count -lt 1000) { throw 'Missing reference sample' }
        Write-Output "Saved synthetic reference probes in $packet"
        return
    }
    $stream = [IO.BinaryReader]::new([IO.File]::OpenRead($packet))
    try {
        foreach ($side in 512,1024) {
            $headerSize = $stream.ReadUInt32()
            if ($headerSize -lt 2 -or $headerSize -gt 65536) { throw 'Unexpected response framing' }
            $meta = [Text.Encoding]::UTF8.GetString($stream.ReadBytes($headerSize)) | ConvertFrom-Json
            $expectedBytes = [int](((($side / 16) * ($side / 16)) + 5) * 1024 * 4)
            if ($meta.side -ne $side -or $meta.source_sha256 -ne $expected -or $meta.bytes -ne $expectedBytes) {
                throw "Unexpected reference for $side"
            }
            $raw = $stream.ReadBytes($expectedBytes)
            if ($raw.Length -ne $expectedBytes -or [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($raw)) -ne $meta.sha256) {
                throw "Invalid $side reference tensor"
            }
            $destination = [IO.File]::Open((Join-Path $folder "conditioning-$side.f32"), [IO.FileMode]::CreateNew)
            try { $destination.Write($raw) } finally { $destination.Dispose() }
            $meta | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $folder "reference-$side.json")
        }
        if ($stream.BaseStream.Position -ne $stream.BaseStream.Length) { throw 'Unexpected reference trailer' }
    } finally { $stream.Dispose() }
}

$native = Join-Path $folder 'native'
$previousHome = $env:TEAMY_MESH_HOME
$previousCache = $env:TEAMY_MESH_CACHE
try {
    $env:TEAMY_MESH_HOME = (New-Item -ItemType Directory -Path (Join-Path $folder 'profile')).FullName
    $env:TEAMY_MESH_CACHE = (Resolve-Path -LiteralPath $Root).Path
    $encode = @('--output-format','json','model','encode','--image',$source)
    if ($ReferenceMachine) {
        Invoke-MeshCpuReference
        if ($TraceOnly) { return }
        $encode += @('--compare', $folder)
    }
    $receipt = Join-Path $folder 'native.json'
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & $exe @encode --output $native > $receipt
    if ($LASTEXITCODE) { throw "Native encoder exited $LASTEXITCODE" }
    $actual = Get-Content -Raw -LiteralPath $receipt | ConvertFrom-Json -Depth 20
    if (!$actual.weights.verified_sha256 -or $actual.sequences.Count -ne 2) { throw 'Incomplete native results' }
    foreach ($item in $actual.sequences) {
        $side = $item.preparation.resolution
        if ($item.progress.items_done -ne 24 -or $item.shape[1] -ne (($side / 16) * ($side / 16) + 5)) { throw 'Unexpected native dimensions' }
        if ($ReferenceMachine) {
            $meta = Get-Content -LiteralPath (Join-Path $folder "reference-$side.json") -Raw | ConvertFrom-Json
            Assert-MeshComparison $item.comparison ($item.shape[1] * 1024) "Python CPU $side"
            if ($item.preparation.pixel_sha256 -ne $meta.pixel_sha256) { throw "Pixel mismatch at $side" }
            if ($actual.weights.verified_sha256 -ne $meta.dino -or $item.comparison.reference_sha256 -ne $meta.sha256) { throw 'Reference identity mismatch' }
        }
        [pscustomobject]@{ Side=$side; Shape=($item.shape -join 'x'); Milliseconds=$item.progress.elapsed_ms; SHA256=$item.sha256; ReferenceError=$item.comparison }
    }
    if (!$SkipExplicit) {
        $second = Join-Path $folder 'explicit.json'
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        & $exe --output-format json model encode --image $source --resolution 512 --attention explicit --compare $native > $second
        if ($LASTEXITCODE) { throw "Direct matrix comparison exited $LASTEXITCODE" }
        $comparison = (Get-Content -Raw -LiteralPath $second | ConvertFrom-Json -Depth 20).sequences[0].comparison
        if ($comparison.reference_sha256 -ne $actual.sequences[0].sha256) { throw 'Wrong native tensor identity' }
        Assert-MeshComparison $comparison (1029 * 1024) "Explicit CPU attention"
        $comparison
    }
} finally {
    $env:TEAMY_MESH_HOME = $previousHome
    $env:TEAMY_MESH_CACHE = $previousCache
}
