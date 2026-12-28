#Requires -Version 7.4
# Independent comparison of a completed native step and the isolated reference packet.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Descriptor,
    [Parameter(Mandatory)][string]$Packet,
    [switch]$Caddy,
    [object]$Schedule,
    [ValidateRange(0,1e20)][double]$MaxRmsError = 0.00002,
    [ValidateRange(0,1e20)][double]$MaxAbsoluteError = 0.0005
)
$ErrorActionPreference = 'Stop'
$meta = Get-Content -LiteralPath $Descriptor -Raw | ConvertFrom-Json
$dense = $meta.stage -eq 'structure'
$tokens = if ($dense) {4096} else {44}
$index=if ($Schedule) {[int]$meta.completed} else {1}
if ($Schedule -and (!$Caddy -or $Schedule.variant -ne 'turbo' -or $Schedule.stage -ne $meta.stage -or
    $Schedule.seed -ne $meta.seed -or $index -lt 1 -or $index -gt $Schedule.steps.Count)) {throw 'Unexpected caddy schedule'}
if ($Caddy) {
    if ($dense -and !$Schedule) { throw 'Select a sparse caddy stage' }
    $case=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw | ConvertFrom-Json
    $grid=if ($dense) {[pscustomobject]@{count=4096;sha256=$null}} elseif ($meta.stage -eq 'shape512') {$case.grid32} else {$case.grid64}
    $features=if ($dense -or $meta.stage -eq 'shape512') {$case.conditioning512} else {$case.conditioning1024}
    if (!$grid -or $grid.count -le 0 -or $grid.count -gt 32768 -or $meta.occupancy_sha256 -ne $grid.sha256 -or
        $meta.conditioning_sha256 -ne $features -or
        ($meta.stage -eq 'texture' -and (!$case.shape -or $meta.shape_sha256 -ne $case.shape))) {
        throw 'Unexpected synthetic caddy inputs'
    }
    $tokens=[int]$grid.count
}
$count = 32*$tokens
$active = if ($dense) {8*$tokens} else {$count}
$length = [int]($count*4)
$seed = if ($meta.stage -eq 'texture') {43} else {42}
$format=if ($meta.PSObject.Properties.Name -contains 'cuda' -and $meta.cuda) {2} else {1}
if ($meta.format -ne $format -or $meta.completed -ne $index -or $meta.stage -notin 'structure','shape512','shape1024','texture' -or
    $meta.variant -ne 'turbo' -or $meta.seed -ne $seed -or $meta.precision -ne 'f32' -or
    $meta.tokens -ne $tokens) { throw 'Expected FP32 Turbo step with the qualified fixture and base seed 42' }
$latent = Get-Item -LiteralPath ([IO.Path]::ChangeExtension($Descriptor,'f32'))
if ($latent.Length -ne $length -or (Get-FileHash -LiteralPath $latent.FullName).Hash -ne $meta.latent_sha256) { throw 'Invalid native latent' }
$reader = [IO.BinaryReader]::new([IO.File]::OpenRead((Resolve-Path -LiteralPath $Packet).Path))
try {
    $len = $reader.ReadUInt32()
    if ($len -lt 2 -or $len -gt 65536) { throw 'Unexpected metadata length' }
    $header = [Text.Encoding]::UTF8.GetString($reader.ReadBytes($len)) | ConvertFrom-Json
    $expected = $reader.ReadBytes($length)
    if ($expected.Length -ne $length -or $reader.BaseStream.Position -ne $reader.BaseStream.Length -or
        [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($expected)) -ne $header.latent) { throw 'Invalid reference packet' }
} finally { $reader.Dispose() }
if (!$dense -and ($header.stage -ne $meta.stage -or $header.occupancy -ne $meta.occupancy_sha256 -or
    $header.shape -ne $meta.shape_sha256)) {throw 'Sparse conditioning identity mismatch'}
if ($header.seed -ne $meta.seed -or $header.weights -ne $meta.weights_sha256 -or
    $header.conditioning -ne $meta.conditioning_sha256 -or $header.device -ne 'cpu' -or
    $header.dtype -ne 'torch.float32' -or ($index -eq 1 -and $header.sigmas[0] -ne 1)) { throw 'Reference inputs or precision differ' }
$scheduleMatch=$true
if ($Schedule) {
    $step=$Schedule.steps[$index-1]
    if ($header.completed -ne $index -or $header.total -ne $Schedule.steps.Count -or $header.stage -ne $meta.stage -or
        $header.guidance -ne $step.guidance -or $header.sigmas.Count -ne 2 -or
        [single]$header.sigmas[0] -ne [single]$step.sigma -or [single]$header.sigmas[1] -ne [single]$step.next_sigma) {
        $scheduleMatch=$false
    }
}
$bytes = [IO.File]::ReadAllBytes($latent.FullName)
$peak = 0.0
$abs = 0.0
$sq = 0.0
$diff = 0
$activeSq = 0.0
for ($i=0; $i -lt $bytes.Length; $i+=4) {
    $delta = [double][BitConverter]::ToSingle($bytes,$i) - [double][BitConverter]::ToSingle($expected,$i)
    if (![double]::IsFinite($delta)) { throw 'Nonfinite result' }
    if ($delta -ne 0) { $diff++ }
    $peak = [Math]::Max($peak,[Math]::Abs($delta))
    $abs += [Math]::Abs($delta)
    $sq += $delta * $delta
    if ($i -lt ($active*4)) { $activeSq += $delta * $delta }
}
$result = [pscustomobject]@{
    Version=$header.version
    Stage=$meta.stage
    Step=$index
    ScheduleMatches=$scheduleMatch
    Sigmas=$header.sigmas
    Guidance=$header.guidance
    Count=$count
    Different=$diff
    Reference=$header.latent
    Native=$meta.latent_sha256
    MAE=$abs/$count
    RMSE=[Math]::Sqrt($sq/$count)
    ActiveRMSE=[Math]::Sqrt($activeSq/$active)
    Peak=$peak
}
$passed=$scheduleMatch -and $result.ActiveRMSE -le $MaxRmsError -and $result.RMSE -le $MaxRmsError -and $peak -le $MaxAbsoluteError
$result | Add-Member -NotePropertyName Passed -NotePropertyValue $passed
$result
if (!$passed) {
    throw "The native flow schedule or output differed beyond the tolerance on step $index"
}
