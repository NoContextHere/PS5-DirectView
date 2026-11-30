# Installs the CUDA 13 compiler/runtime and the TensorRT 11 SDK on a GitHub
# Windows runner so CI can build DirectView with NIRE and RIFE switched on.
#
# CUDA comes from NVIDIA's public redistributable archives (no installer, no
# login). TensorRT first tries NVIDIA's Windows SDK zip; if that cannot be
# downloaded it is assembled from NVIDIA's public pieces instead: the DLLs
# from the official tensorrt-cu13-libs wheel on pypi.nvidia.com, the public
# headers from NVIDIA's open-source TensorRT and onnx-tensorrt repositories at
# the same version, and import libraries generated from the DLL exports.
#
# Writes CUDA_PATH, TENSORRT_ROOT and TENSORRT_BIN to $env:GITHUB_ENV.

param(
  [string]$CudaMajor = '13',
  [string]$TrtVersion = '11.5.0.63',
  [string]$Root = 'C:\gpu-sdk'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# MSVC tools (dumpbin, lib) for generating import libraries.
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
New-Item -ItemType Directory -Force $Root | Out-Null

function Get-Url([string]$Url, [string]$OutFile) {
  for ($i = 1; $i -le 4; $i++) {
    try {
      Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -MaximumRedirection 10
      return $true
    } catch {
      $code = $_.Exception.Response.StatusCode.value__
      if ($code -eq 404 -or $code -eq 403) { return $false }
      Write-Host "  attempt $i failed: $($_.Exception.Message)"
      Start-Sleep -Seconds (5 * $i)
    }
  }
  return $false
}

# ---------------------------------------------------------------- CUDA ------
$redist = 'https://developer.download.nvidia.com/compute/cuda/redist/'
$index = (Invoke-WebRequest -Uri $redist -UseBasicParsing).Content
$versions = [regex]::Matches($index, "redistrib_($CudaMajor\.\d+\.\d+)\.json") |
  ForEach-Object { [version]$_.Groups[1].Value } | Sort-Object -Unique
if (-not $versions) { throw "No CUDA $CudaMajor.x redistributable manifest found at $redist" }
$cudaVersion = $versions[-1].ToString()
Write-Host "CUDA redistributable: $cudaVersion"
$manifest = Invoke-RestMethod -Uri "$redist/redistrib_$cudaVersion.json"

$cudaRoot = Join-Path $Root "cuda-$cudaVersion"
New-Item -ItemType Directory -Force $cudaRoot | Out-Null
$wanted = @('cuda_nvcc', 'cuda_cudart', 'cuda_crt', 'libnvvm', 'cuda_nvrtc')
$wanted += $manifest.PSObject.Properties.Name | Where-Object { $_ -match 'cccl' }
Write-Host "Components: $($wanted -join ', ')"
foreach ($name in $wanted) {
  $component = $manifest.$name
  if (-not $component) { Write-Host "  ($name not in this release, skipped)"; continue }
  $win = $component.'windows-x86_64'
  if (-not $win) { Write-Host "  ($name has no Windows build, skipped)"; continue }
  $zip = Join-Path $Root "$name.zip"
  Write-Host "  $name $($component.version)"
  if (-not (Get-Url "$redist/$($win.relative_path)" $zip)) { throw "Download failed: $name" }
  $tmp = Join-Path $Root "x-$name"
  Expand-Archive $zip $tmp -Force
  $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
  Copy-Item "$($inner.FullName)\*" $cudaRoot -Recurse -Force
  Remove-Item $zip, $tmp -Recurse -Force
}
# CMake's FindCUDAToolkit (13.x) expects include\cccl to exist.
New-Item -ItemType Directory -Force "$cudaRoot\include\cccl" | Out-Null
& "$cudaRoot\bin\nvcc.exe" --version
if ($LASTEXITCODE -ne 0) { throw 'nvcc does not run' }

# ------------------------------------------------------------ TensorRT ------
$trtRoot = Join-Path $Root "TensorRT-$TrtVersion"
$parts = $TrtVersion.Split('.')
$trtShort = "$($parts[0]).$($parts[1]).$($parts[2])"
$trtMajor = $parts[0]
$cudaMinorMax = [int]$versions[-1].Minor

$zipOk = $false
$candidates = @()
foreach ($minor in $cudaMinorMax..0) {
  foreach ($os in 'win10', 'amd64') {
    $candidates += "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/$trtShort/zip/TensorRT-$TrtVersion.Windows.$os.cuda-$CudaMajor.$minor.zip"
  }
}
$candidates += "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/$trtShort/zip/TensorRT-$TrtVersion.Windows.win10.cuda-$CudaMajor.x.zip"
foreach ($url in $candidates) {
  $zip = Join-Path $Root 'trt.zip'
  Write-Host "  trying $url"
  if ((Get-Url $url $zip) -and ((Get-Item $zip).Length -gt 50MB)) {
    $tmp = Join-Path $Root 'x-trt'
    Expand-Archive $zip $tmp -Force
    $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
    Move-Item $inner.FullName $trtRoot
    Remove-Item $zip, $tmp -Recurse -Force
    $zipOk = $true
    Write-Host "TensorRT: SDK zip from $url"
    break
  }
}

if (-not $zipOk) {
  Write-Host 'TensorRT SDK zip not downloadable here; assembling from the public wheel + headers.'
  New-Item -ItemType Directory -Force "$trtRoot\include", "$trtRoot\lib", "$trtRoot\bin" | Out-Null

  # DLLs: official NVIDIA wheel.
  $wheelDir = Join-Path $Root 'wheel'
  python -m pip download "tensorrt-cu$CudaMajor-libs==$TrtVersion" --no-deps --only-binary ':all:' `
    --platform win_amd64 --python-version 3.12 --extra-index-url https://pypi.nvidia.com -d $wheelDir
  if ($LASTEXITCODE -ne 0) { throw 'TensorRT wheel download failed' }
  $whl = Get-ChildItem $wheelDir -Filter '*.whl' | Select-Object -First 1
  $tmp = Join-Path $Root 'x-whl'
  $whlZip = Join-Path $Root 'trt-wheel.zip'
  Copy-Item $whl.FullName $whlZip
  Expand-Archive $whlZip $tmp -Force
  Get-ChildItem $tmp -Recurse -Filter '*.dll' | Copy-Item -Destination "$trtRoot\bin"
  Get-ChildItem $tmp -Recurse -Filter '*.lib' | Copy-Item -Destination "$trtRoot\lib"
  # Keep NVIDIA's licence / notice files from the wheel: they ship with the DLLs in the release zip.
  New-Item -ItemType Directory -Force "$trtRoot\doc" | Out-Null
  Get-ChildItem $tmp -Recurse -File | Where-Object { $_.Name -match '^(LICEN[CS]E|NOTICE)|licen[cs]e' } |
    ForEach-Object { Write-Host "  licence file: $($_.Name)"; Copy-Item $_.FullName "$trtRoot\doc" }
  Write-Host 'Wheel DLLs:'; Get-ChildItem "$trtRoot\bin" | ForEach-Object { "  $($_.Name)  $([math]::Round($_.Length/1MB)) MB" }

  # Headers: NVIDIA's open-source repos at the matching release.
  $src = Join-Path $Root 'trt-oss'
  $branch = "release/$($parts[0]).$($parts[1])"
  git clone --depth 1 --branch $branch https://github.com/NVIDIA/TensorRT.git $src 2>&1 | Write-Host
  if ($LASTEXITCODE -ne 0) {
    Write-Host "  no $branch branch, using the default branch"
    git clone --depth 1 https://github.com/NVIDIA/TensorRT.git $src 2>&1 | Write-Host
  }
  Copy-Item "$src\include\*.h" "$trtRoot\include"
  $onnx = Join-Path $Root 'onnx-trt'
  git clone --depth 1 --branch $branch https://github.com/onnx/onnx-tensorrt.git $onnx 2>&1 | Write-Host
  if ($LASTEXITCODE -ne 0) { git clone --depth 1 https://github.com/onnx/onnx-tensorrt.git $onnx 2>&1 | Write-Host }
  Copy-Item "$onnx\NvOnnxParser.h" "$trtRoot\include"
  Select-String -Path "$trtRoot\include\NvInferVersion.h" -Pattern 'define TRT_(MAJOR|MINOR|PATCH|BUILD)_ENTERPRISE|define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD)|define TRT_(MAJOR|MINOR|PATCH|BUILD)' |
    ForEach-Object { "  $($_.Line.Trim())" }

  # Import libraries generated from the DLL exports (MSVC dumpbin + lib).
  foreach ($base in "nvinfer_$trtMajor", "nvonnxparser_$trtMajor") {
    if (Test-Path "$trtRoot\lib\$base.lib") { continue }
    $dll = "$trtRoot\bin\$base.dll"
    if (-not (Test-Path $dll)) { throw "$base.dll missing from the wheel" }
    $exports = dumpbin /nologo /exports $dll
    $names = foreach ($line in $exports) {
      if ($line -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]{8}\s+(\S+)') { $Matches[1] }
    }
    if (-not $names) { throw "No exports read from $base.dll" }
    @("LIBRARY $base", 'EXPORTS') + $names | Set-Content -Encoding ascii "$Root\$base.def"
    lib /nologo /machine:x64 /def:"$Root\$base.def" /out:"$trtRoot\lib\$base.lib"
    if ($LASTEXITCODE -ne 0) { throw "lib.exe failed for $base" }
    Write-Host "  generated $base.lib ($($names.Count) exports)"
  }
}

# The zip keeps DLLs in lib\ on some releases and bin\ on others.
$trtBin = if (Test-Path "$trtRoot\bin\nvinfer_$trtMajor.dll") { "$trtRoot\bin" } else { "$trtRoot\lib" }

"CUDA_PATH=$cudaRoot" | Out-File -Append -Encoding utf8 $env:GITHUB_ENV
"CUDAToolkit_ROOT=$cudaRoot" | Out-File -Append -Encoding utf8 $env:GITHUB_ENV
"TENSORRT_ROOT=$trtRoot" | Out-File -Append -Encoding utf8 $env:GITHUB_ENV
"TENSORRT_BIN=$trtBin" | Out-File -Append -Encoding utf8 $env:GITHUB_ENV
"CUDA_REDIST_VERSION=$cudaVersion" | Out-File -Append -Encoding utf8 $env:GITHUB_ENV
"$cudaRoot\bin" | Out-File -Append -Encoding utf8 $env:GITHUB_PATH
Write-Host "Done. CUDA $cudaVersion at $cudaRoot, TensorRT at $trtRoot (DLLs in $trtBin)"
