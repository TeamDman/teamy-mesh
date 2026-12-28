#Requires -Version 7.4
# A full-resolution synthetic decoder comparison takes many minutes on one
# CPU thread. Each group is independent and may be retried with a new Run.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidateSet('cascade','detail')][string[]]$Groups=@('cascade','detail'),
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [string]$Root=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis')
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$data=(Resolve-Path -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun/probes")).Path
$folder=Join-Path $scratch "caddy-decoders-$Run"
if (Test-Path -LiteralPath $folder) {throw 'Use a new run name'}
$arguments=@{
    Fixture=$data
    Cascade=Join-Path $data 'decode-Cascade'
    Surface=Join-Path $data 'decode-Surface'
    Texture=Join-Path $data 'decode-Texture'
}
foreach($group in $Groups) {
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    if (Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue) {
        throw 'A Steam app is running. Deferring the CPU test.'
    }
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB free host RAM'}
    $required=if ($group -eq 'cascade') {@('Cascade')} else {@('Surface','Texture')}
    foreach ($target in $required) {
        $report=Get-Content -LiteralPath (Join-Path $arguments[$target] 'decode.json') -Raw|ConvertFrom-Json
        if ($report.target -ne $target -or $report.precision -ne 'f32') {throw 'Expected an FP32 native decoder result'}
    }
    $out=(New-Item -ItemType Directory -Path (Join-Path $folder $group)).FullName
    $clock=[Diagnostics.Stopwatch]::StartNew()
    Write-Host "Comparing the $group decoders on retained full-resolution caddy latents"
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -Probe sparse -Decoders $group -CaddyRun $WorkerRun -Root $Root -Folder $out -ReferenceMachine $ReferenceMachine
    $clock.Stop()
    $rows=[Collections.Generic.List[object]]::new()
    $complete=$false
    try {
        & (Join-Path $PSScriptRoot 'Compare-Sparse.ps1') @arguments -Group $group -Packet (Join-Path $out 'reference.bin') |
            ForEach-Object { $rows.Add($_); $_ }
        $complete=$true
    } finally {
        [ordered]@{
            Group=$group
            Passed=$complete
            ReferenceWallSeconds=$clock.Elapsed.TotalSeconds
            Files=$rows.ToArray()
        } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $out 'comparison.json') -Encoding utf8NoBOM
    }
}
