#Requires -Version 7.4
# Compare the entire Turbo schedule of each network independently. The
# isolated pass reuses its own preceding output and the same stage inputs.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$WorkerRun,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidateSet('structure','shape512','shape1024','texture')][string[]]$Stages=@('structure','shape512','shape1024','texture'),
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [ValidateRange(0,12)][int]$Through=0,
    [switch]$Resume,
    [string]$Root=(Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis'),
    [string]$Executable
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
$plans=& $Executable --output-format json model schedule --variant turbo --seed 42 | ConvertFrom-Json -Depth 20
if ($LASTEXITCODE -or $plans.Count -ne 4) {throw 'Cannot read native Turbo schedule'}
$scratch=Join-Path (Split-Path $PSScriptRoot) '.scratch'
$data=(Resolve-Path -LiteralPath (Join-Path $scratch "native-worker-$WorkerRun/probes")).Path
$folder=Join-Path $scratch "caddy-schedule-$Run"
if ($Resume) {
    $item=Get-Item -LiteralPath $folder
    if (!$item.PSIsContainer -or $item.LinkType) {throw 'Expected an existing schedule folder'}
} else {
    $null=New-Item -ItemType Directory -Path $folder
}
Write-Host "Schedule test $Run in $folder"
$failures=[Collections.Generic.List[string]]::new()
foreach($choice in $Stages) {
    $stage=$choice.ToLowerInvariant()
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
    if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 14MB) {throw 'Need 14 GiB free host RAM'}
    $plan=$plans | Where-Object { $_.stage -eq $stage }
    $wanted=if ($Through) { $Through } else { $plan.steps.Count }
    if ($wanted -gt $plan.steps.Count) {throw "Too many steps requested for $stage"}
    $out=Join-Path $folder $stage
    $native=Join-Path $data "flow-$stage"
    for ($i=1;$i -le $wanted;$i++) {
        $name=Join-Path $native ('step-{0:d2}.json' -f $i)
        $step=Get-Content -LiteralPath $name -Raw | ConvertFrom-Json
        $sample=Get-Item -LiteralPath ([IO.Path]::ChangeExtension($name,'f32'))
        if ($step.stage -cne $stage -or $step.completed -ne $i -or $step.precision -ne 'f32' -or
            $step.variant -ne 'turbo' -or $step.seed -ne $plan.seed -or $sample.LinkType -or
            $sample.Length -gt 4MB -or $sample.Length -ne 128*$step.tokens -or
            (Get-FileHash -LiteralPath $sample.FullName).Hash -ne $step.latent_sha256) {
            throw "Invalid native $stage step $i"
        }
    }
    if (!(Test-Path -LiteralPath $out)) { $null=New-Item -ItemType Directory -Path $out }
    $arguments=@{
        Probe='flow'
        Stage=$stage
        Through=$wanted
        Trajectory=$true
        CaddyRun=$WorkerRun
        Root=$Root
        Folder=$out
        ReferenceMachine=$ReferenceMachine
    }
    & (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') @arguments
    & (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
    for ($i=1; $i -le $wanted; $i++) {
        & (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
        $name='step-{0:d2}' -f $i
        $packet=Join-Path $out "$name.bin"
        $descriptor=Join-Path $native "$name.json"
        $report=Join-Path $out "$name.comparison.json"
        $row=$null
        try {
            & (Join-Path $PSScriptRoot 'Compare-Flow.ps1') -Caddy -Schedule $plan -Descriptor $descriptor -Packet $packet |
                ForEach-Object { $row=$_ }
        } catch {
            if (!$row -or $row.Passed) { throw }
        }
        if (!$row) {throw 'Missing comparison row'}
        if (!$row.Passed) { $failures.Add("$stage/$name") }
        $json=$row | ConvertTo-Json -Depth 6
        if (Test-Path -LiteralPath $report) {
            $existing=Get-Content -LiteralPath $report -Raw
            if ($existing.TrimEnd() -cne $json.TrimEnd()) {throw "Existing comparison disagrees for $stage/$name"}
        } else {
            $json | Set-Content -LiteralPath $report -Encoding utf8NoBOM
        }
        $row
    }
}
if ($failures.Count) {throw "Numerical or schedule mismatch at $($failures -join ', ')"}
Write-Host "All requested steps passed for $Run"
