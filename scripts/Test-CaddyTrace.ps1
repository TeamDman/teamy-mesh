#Requires -Version 7.4
# Explicit GPU qualification. Use only the existing synthetic caddy, a quiet
# machine, and the pinned local container. No visible windows or service changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory,ParameterSetName='Generate')][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [Parameter(Mandatory,ParameterSetName='Check')][switch]$CheckOnly,
    [switch]$Operators,
    [string]$Executable,
    [string]$Fixture=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis/caddy-input/input.png')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
$Fixture=(Resolve-Path -LiteralPath $Fixture).Path
$known=Get-Content -LiteralPath (Join-Path $PSScriptRoot '../reference/caddy.json') -Raw|ConvertFrom-Json
if ((Get-Item -LiteralPath $Fixture).LinkType -or (Get-FileHash -LiteralPath $Fixture).Hash -ne $known.source) {
    throw 'Use the qualified synthetic caddy only'
}
$root=Join-Path (Split-Path $PSScriptRoot) ".scratch/caddy-trace-$Run"
function Invoke-MeshTraceTest([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $json=& $Executable --output-format json @Arguments
    if ($LASTEXITCODE) {throw "Mesh failed during $Arguments"}
    $json | ConvertFrom-Json -Depth 64
}
$capture=Join-Path $root 'capture'
if (!$CheckOnly) {
    & (Join-Path $PSScriptRoot 'Assert-MeshReferenceHost.ps1') -ReferenceMachine $ReferenceMachine
    if (Test-Path -LiteralPath $root) {throw 'Use an unused run ID'}
    $oldHome=$env:TEAMY_MESH_HOME
    try {
        $initial=Invoke-MeshTraceTest model admission --variant turbo --exporter hybrid
        if (!$initial.eligible -or $initial.pending_mib) {throw "Defer. Pending $($initial.pending_mib) MiB. $($initial.reason)"}
        $null=New-Item -ItemType Directory -Path $root
        $env:TEAMY_MESH_HOME=Join-Path $root 'profile'
        $null=Invoke-MeshTraceTest config set --machine $ReferenceMachine
        $null=Invoke-MeshTraceTest config validate --variant turbo
        $budget=Invoke-MeshTraceTest model admission --variant turbo --exporter hybrid
        $budget |ConvertTo-Json |Set-Content -LiteralPath "$root/admission.json"
        if (!$budget.eligible) {throw $budget.reason}
        & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
        $command=@('model','trace','--image',$Fixture,'--output',$capture)
        if ($Operators) { $command+='--operators' }
        $result=Invoke-MeshTraceTest @command
        if ($result.source_sha256 -ne $known.source) {throw 'Unexpected capture source'}
    } finally {
        $env:TEAMY_MESH_HOME=$oldHome
    }
}
$report=Get-Content -LiteralPath "$capture/trace.json" -Raw|ConvertFrom-Json -Depth 64
$manifest=Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../reference/weights.json')
if ($report.image_id -cne 'f9bcc7bf7b9bf2e6bfadb650b39e89d2e4fb3845ae041bd203dadfc598452c0f' -or
    $report.source_sha256 -ne $known.source -or $manifest.Hash -ne $report.weights_manifest_sha256 -or
    $report.settings.variant -ne 'turbo' -or $report.settings.seed -ne 42 -or $report.settings.exporter -ne 'hybrid' -or
    $report.settings.triangles -ne 20000 -or $report.settings.resolution -ne 1024 -or
    $report.settings.remesh -ne 128 -or $report.settings.texture -ne 1024 -or
    $report.gpu_stages.stage -notcontains 'loading models' -or $report.gpu_stages.stage -notcontains 'export') {
    throw 'Trace recipe does not match the pinned synthetic workload'
}
$expected='conditioning-512','conditioning-1024','structure','occupancy-32','shape512','occupancy-64','shape1024','texture'
if ($Operators -and $report.parts.Count -ne 9) {throw 'Missing structure observations'}
if ($report.parts.Count -eq 9) {
    $expected+='structure-operators'
    $matrix=$report.parts[8]
    if (($matrix.shape -join 'x') -notin '90x1031','90x1160' -or $matrix.dtype -cne 'torch.float32' -or
        $matrix.size -ne 90*$matrix.shape[1]*4) { throw 'Unexpected structure observation layout' }
}
if ($report.parts.Count -ne $expected.Count) {throw 'Incorrect number of synthetic frames'}
for($i=0;$i -lt $expected.Count;$i++){
    $part=$report.parts[$i]
    $name=$expected[$i]
    if ($part.name -cne $name -or $part.torch_version -cne '2.11.0+cu128') {throw 'Unexpected part or runtime'}
    $extension=if ($name.StartsWith('occupancy-')){'u8'}else{'f32'}
    $file=Get-Item -LiteralPath "$capture/$name.$extension"
    if ($file.LinkType -or $file.Length -ne $part.size -or $file.Length -gt 17MB -or (Get-FileHash -LiteralPath $file.FullName).Hash -ne $part.sha256){
        throw "Trace packet integrity failure for $name"
    }
    [pscustomobject]@{Name=$name;Shape=$part.shape -join 'x';Type=$part.dtype;Bytes=$part.size;Hash=$part.sha256}
}
$audit=Invoke-MeshTraceTest inspect --glb "$capture/model.glb"
if ((Get-FileHash -LiteralPath "$capture/model.glb").Hash -ne $report.glb_sha256 -or $audit.triangles -ne 20000 -or
    $audit.embedded_maps.Count -ne 2 -or $audit.texture_size[0] -ne 1024) {throw 'Trace GLB read-back mismatch'}
Write-Host "Qualified trace framing and read-back in $capture. Exclude instrumented runs from benchmarks."
