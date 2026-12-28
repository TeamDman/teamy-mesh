#Requires -Version 7.4
# Dot-source in a dedicated local PowerShell process. Only this process and its
# children see these settings. No installer, registry change or DLL copying.
param([string]$LibTorchRoot = $env:LIBTORCH, [switch]$Cuda)
$ErrorActionPreference = 'Stop'
if (!$LibTorchRoot) {
    $programming = Split-Path (Split-Path (Split-Path $PSScriptRoot))
    $LibTorchRoot = Join-Path $programming 'Caches\teamy-tts-libtorch-2.11.0-cu128\libtorch'
}
if (Test-Path Env:LIBTORCH_USE_PYTORCH) { throw 'Use a LibTorch-only shell with LIBTORCH_USE_PYTORCH unset.' }
if (Test-Path Env:LIBTORCH_BYPASS_VERSION_CHECK) { throw 'Use a shell with LIBTORCH_BYPASS_VERSION_CHECK unset.' }
$resolved = (Resolve-Path -LiteralPath $LibTorchRoot -ErrorAction Stop).Path
$version = (Get-Content -LiteralPath (Join-Path $resolved 'build-version') -Raw).Trim()
if (($version -split '\+')[0] -ne '2.11.0') { throw "Expected LibTorch 2.11.0, found $version" }
$env:LIBTORCH = $resolved
$env:PATH = (Join-Path $resolved 'lib') + [IO.Path]::PathSeparator + $env:PATH
if ($Cuda) {
    if ($version -ne '2.11.0+cu128' -or !(Test-Path -LiteralPath (Join-Path $resolved 'lib/torch_cuda.dll'))) {
        throw 'The guarded CUDA flow requires the qualified LibTorch 2.11.0+cu128 build'
    }
    if ($env:PYTORCH_CUDA_ALLOC_CONF -or $env:PYTORCH_NO_CUDA_MEMORY_CACHING -or $env:TORCH_ALLOW_TF32_CUBLAS_OVERRIDE) {
        throw 'Use a dedicated shell without conflicting CUDA overrides'
    }
    $env:CUDA_VISIBLE_DEVICES='0'
    $env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
    $env:NVIDIA_TF32_OVERRIDE='0'
    $env:PYTORCH_ALLOC_CONF='per_process_memory_fraction:0.5'
} else {
    $env:CUDA_VISIBLE_DEVICES = '-1'
}
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
