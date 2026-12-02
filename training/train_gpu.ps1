# Train on the AMD RX 5500M (gfx1012) through ZLUDA. Extra args go to train_include.py.
# Needs: AMD HIP SDK 6.2, training\.venv-zluda (torch 2.7.1+cu118 with ZLUDA DLLs in torch\lib)
# and training\.zluda (ZLUDA rocm6 build + gfx1012 rocBLAS kernels). See README "GPU training".
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$hip = if ($env:HIP_PATH) { $env:HIP_PATH } else { 'C:\Program Files\AMD\ROCm\6.2\' }
if (-not (Test-Path "$hip\bin\amdhip64_6.dll")) { throw "HIP SDK 6.2 not found at $hip" }
$env:HIP_PATH = $hip
$env:ROCBLAS_TENSILE_LIBPATH = "$here\.zluda\rocblas-gfx1012\rocblas\library"
$env:DISABLE_ADDMM_CUDA_LT = '1'
$env:PATH = "$here\.zluda\zluda;$here\.zluda\rocblas-gfx1012;$hip\bin;$env:PATH"
Push-Location $here
try { & "$here\.venv-zluda\Scripts\python.exe" -u train_include.py --device cuda --threads 6 @args; exit $LASTEXITCODE }
finally { Pop-Location }
