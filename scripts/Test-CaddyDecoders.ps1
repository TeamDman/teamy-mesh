#Requires -Version 7.4
# A full-resolution synthetic decoder comparison takes many minutes on one
# CPU thread. Each group is independent and may be retried with a new Run.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [switch]$CheckOnly,
    [ValidateSet('cascade','detail')][string[]]$Groups=@('cascade','detail'),
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [string]$Root=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$data=(Resolve-Path -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun/probes")).Path
$folder=Join-Path $scratch "caddy-decoders-$Run"
if ($CheckOnly) {
    $item=Get-Item -LiteralPath $folder
    if (!$item.PSIsContainer -or $item.LinkType) {throw 'Expected a private decoder run'}
} elseif (!$ReferenceMachine -or (Test-Path -LiteralPath $folder)) {
    throw 'Supply an already running reference connection and a new run name'
}
$mesh=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1')
$arguments=@{
    Fixture=$data
    Cascade=Join-Path $data 'decode-Cascade'
    Surface=Join-Path $data 'decode-Surface'
    Texture=Join-Path $data 'decode-Texture'
}
foreach($group in $Groups) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if (!$CheckOnly -and (Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB free host RAM'}
    $required=if ($group -eq 'cascade') {@('Cascade')} else {@('Surface','Texture')}
    foreach ($target in $required) {
        $report=Get-Content -LiteralPath (Join-Path $arguments[$target] 'decode.json') -Raw|ConvertFrom-Json
        if ($report.target -ne $target -or $report.precision -ne 'f32') {throw 'Expected an FP32 native decoder result'}
    }
    $out=Join-Path $folder $group
    $packet=Join-Path $out 'reference.bin'
    if (!$CheckOnly) {
        $out=(New-Item -ItemType Directory -Path $out).FullName
        $clock=[Diagnostics.Stopwatch]::StartNew()
        Write-Host "Comparing the $group decoders on retained full-resolution caddy latents"
        & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -Probe sparse -Decoders $group -CaddyRun $WorkerRun -Root $Root -Folder $out -ReferenceMachine $ReferenceMachine
        $clock.Stop()
    }
    $aligned=$null
    if ($group -eq 'detail') {
        $raw=& $mesh --output-format json model compare --surface $arguments.Surface --appearance $arguments.Texture --reference $packet
        if ($LASTEXITCODE) {throw 'Cell comparison failed'}
        $aligned=$raw|ConvertFrom-Json -Depth 10
        $aligned
    }
    $rows=[Collections.Generic.List[object]]::new()
    $complete=$false
    try {
        & (Join-Path $PSScriptRoot 'Compare-Sparse.ps1') @arguments -Group $group -Packet (Join-Path $out 'reference.bin') |
            ForEach-Object { $rows.Add($_); $_ }
        if ($aligned -and !$aligned.passed) {throw 'Aligned measurement disagrees with the file-level check'}
        $complete=$true
    } finally {
        if (!$CheckOnly) {
          [ordered]@{
            Group=$group
            Passed=$complete
            ReferenceWallSeconds=$clock.Elapsed.TotalSeconds
            Files=$rows.ToArray()
            Aligned=$aligned
          } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $out 'comparison.json') -Encoding utf8NoBOM
        }
    }
}
