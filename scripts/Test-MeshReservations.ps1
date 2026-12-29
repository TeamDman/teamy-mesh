#Requires -Version 7.4
# Inspect admission on a qualified machine. No model, CUDA context or worker.
# Only the two fresh synthetic profiles receive short-lived reservations.
[CmdletBinding()]
param(
    [string]$Executable,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run=[guid]::NewGuid().ToString('N'),
    [switch]$TemporaryOutput
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if (!$Executable) { $Executable=& (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') }
$Executable=(Resolve-Path -LiteralPath $Executable).Path
$base=& (Join-Path $PSScriptRoot 'Get-MeshTestRoot.ps1') -TemporaryOutput:$TemporaryOutput
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1') -Destination $base
& (Join-Path $PSScriptRoot 'Assert-MeshTestActivity.ps1')
$root=Join-Path $base "reservations-$Run"
if (Test-Path -LiteralPath $root) {throw 'Choose a new reservation test name'}
if ($env:TEAMY_MESH_GPU_COORDINATOR_DIR) {throw 'Use a fresh shell without an existing coordinator for this isolated check'}
$null=New-Item -ItemType Directory -Path $root
$profileRoot=Join-Path $root 'isolated client'
$coordinator=Join-Path $root 'isolated coordinator'
$oldHome=$env:TEAMY_MESH_HOME
$oldCoordinator=$env:TEAMY_MESH_GPU_COORDINATOR_DIR

function Invoke-MeshReserveCheck([Parameter(ValueFromRemainingArguments)][string[]]$Arguments) {
    $reply=& $Executable --output-format json model @Arguments
    if ($LASTEXITCODE) {throw 'Mesh capacity probe failed'}
    $reply|ConvertFrom-Json -Depth 16
}

function Set-MeshTestReservation([string]$HomeDirectory, [int]$MiB) {
    if ($HomeDirectory -cnotin $profileRoot,$coordinator) {throw 'Unexpected reservation target'}
    $env:TEAMY_MESH_HOME=$HomeDirectory
    $row=Invoke-MeshReserveCheck reserve --mib $MiB --seconds 120
    if ($row.pending_mib -ne $MiB) {throw 'Unconfirmed test reservation'}
    $env:TEAMY_MESH_HOME=$profileRoot
}

function Confirm-MeshTestReservation([int]$Extra) {
    $receipt=Invoke-MeshReserveCheck admission --native-stage pipeline
    if ($receipt.pending_mib -ne ($baseline.pending_mib+$Extra) -or
        $receipt.required_free_mib -ne ($baseline.required_free_mib+$Extra) -or
        $receipt.safety_mib -lt 2048 -or ($Extra -gt $receipt.total_mib -and $receipt.eligible)) {
        throw "Incorrect effective reservation. Expected $Extra MiB over the baseline."
    }
    [pscustomobject]@{
        AdditionalMiB=$Extra; PendingMiB=$receipt.pending_mib; RequiredMiB=$receipt.required_free_mib
        Eligible=$receipt.eligible
    }
}

try {
    $env:TEAMY_MESH_HOME=$profileRoot
    $baseline=Invoke-MeshReserveCheck admission --native-stage pipeline
    Set-MeshTestReservation $profileRoot 128
    Confirm-MeshTestReservation 128
    $env:TEAMY_MESH_GPU_COORDINATOR_DIR=$profileRoot
    Confirm-MeshTestReservation 128
    Set-MeshTestReservation $coordinator 512
    $env:TEAMY_MESH_GPU_COORDINATOR_DIR=$coordinator
    Confirm-MeshTestReservation 640
    Set-MeshTestReservation $coordinator 24564
    Confirm-MeshTestReservation 24692
    Set-MeshTestReservation $coordinator 0
    Set-MeshTestReservation $profileRoot 0
    Confirm-MeshTestReservation 0
    $env:TEAMY_MESH_GPU_COORDINATOR_DIR=Join-Path $root 'absent'
    $null=& $Executable --output-format json model admission --native-stage pipeline 2>&1
    if (!$LASTEXITCODE) {throw 'Missing coordinator accepted'}
    $env:TEAMY_MESH_GPU_COORDINATOR_DIR=$coordinator
    Confirm-MeshTestReservation 0
} finally {
    $env:TEAMY_MESH_GPU_COORDINATOR_DIR=$oldCoordinator
    $env:TEAMY_MESH_HOME=$oldHome
}
