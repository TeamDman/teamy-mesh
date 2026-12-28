#Requires -Version 7.4
# Exact, model-free schedule comparison for both variants and all four stages.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')][string]$ReferenceMachine,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [string]$Executable
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
if ((Get-CimInstance -ClassName Win32_OperatingSystem).FreePhysicalMemory -lt 8MB) {throw 'Need 8 GiB free host RAM'}
$folder=(New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "../.scratch/plans-$Run")).FullName
& (Join-Path $PSScriptRoot 'Invoke-MeshCpuProbe.ps1') -ReferenceMachine $ReferenceMachine -Probe schedule -Root $folder -Folder $folder
$data=Get-Content -LiteralPath (Join-Path $folder 'reference.bin') -Raw -Encoding utf8 |ConvertFrom-Json -Depth 12
if($data.plans.Count -ne 8) {throw 'Expected both variants and all four flow schedules'}
$rows=foreach($variant in 'turbo','stock') {
    $plans=& $Executable --output-format json model schedule --variant $variant --seed 42 |ConvertFrom-Json -Depth 18
    if($LASTEXITCODE -or $plans.Count -ne 4) {throw 'Native schedule failed'}
    foreach($stage in 'structure','shape512','shape1024','texture') {
        $native=@($plans | Where-Object { $_.variant -eq $variant -and $_.stage -eq $stage })
        $ref=@($data.plans | Where-Object { $_.variant -eq $variant -and $_.stage -eq $stage })
        if($native.Count -ne 1 -or $ref.Count -ne 1) {throw 'Missing or duplicate schedule'}
        $plan=$native[0]
        $oracle=$ref[0]
        if($plan.steps.Count+1 -ne $oracle.sigmas.Count -or $plan.steps.Count -ne $oracle.guidance.Count -or
            $oracle.seed -ne $plan.seed) {throw 'Wrong schedule length or seed'}
        $diff=0
        for($i=0;$i -lt $plan.steps.Count;$i++){
            $step=$plan.steps[$i]
            if ([single]$oracle.sigmas[$i] -ne [single]$step.sigma -or
                [single]$oracle.sigmas[$i+1] -ne [single]$step.next_sigma -or
                $oracle.guidance[$i] -ne $step.guidance) { $diff++ }
        }
        [pscustomobject]@{Variant=$variant;Stage=$stage;Steps=$plan.steps.Count;Differences=$diff}
    }
}
$rows | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'comparison.json') -Encoding utf8NoBOM
$rows
if (($rows |Measure-Object -Property Steps -Sum).Sum -ne 80 -or ($rows |Where-Object Differences)) {throw 'Schedule mismatch'}
Write-Host "All 80 steps matched. PyTorch $($data.torch), attention $($data.backend)."
