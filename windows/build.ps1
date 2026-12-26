# Builds PearlMiner.exe on Windows. Run from the repository root:
#
#   powershell -ExecutionPolicy Bypass -File windows\build.ps1 [-TorBundle <dir>] [-Vcpkg <dir>] [-Cuda <dir>]
#                                                             [-BuildDir <dir>] [-Archs "50;61;75;86;89;120"] [-Clean]
#
# Requirements (see docs/WINDOWS.md):
#   - Visual Studio 2022 (Build Tools are enough) with the C++ workload (found with vswhere)
#   - CUDA Toolkit 12.x (12.9 tested; CUDA 13 dropped sm_50/sm_61, adjust -Archs if you use it)
#   - CMake 3.22+ and Ninja on PATH (Ninja installed by winget is found automatically)
#   - vcpkg with openssl:x64-windows-static installed
#   - the official Tor Expert Bundle for Windows, unpacked (tor\tor.exe and
#     tor\pluggable_transports\lyrebird.exe must exist below -TorBundle)
#   - kernels\gemm_sm89_hand.cubin (+ .sha256, .info) from the Linux build (windows/export_hand_cubin.sh);
#     optional: without it the executable uses the compiled kernel only (-NoHandCubin to skip it on purpose)
param(
    [string]$TorBundle = $(if ($env:TOR_BUNDLE_DIR) { $env:TOR_BUNDLE_DIR } else { "C:\dev\tor-bundle" }),
    [string]$Vcpkg = $(if ($env:VCPKG_ROOT) { $env:VCPKG_ROOT } else { "C:\dev\vcpkg" }),
    [string]$Cuda = $(if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9" }),
    [string]$BuildDir = "build-win",
    [string]$Archs = "50;61;75;86;89;120",
    [switch]$NoHandCubin,
    [switch]$Clean
)
$ErrorActionPreference = "Stop"

function Need($path, $what) { if (-not (Test-Path $path)) { throw "$what not found: $path" } }
Need "$TorBundle\tor\tor.exe" "Tor Expert Bundle (tor.exe)"
Need "$TorBundle\tor\pluggable_transports\lyrebird.exe" "Tor Expert Bundle (lyrebird.exe)"
Need "$Vcpkg\scripts\buildsystems\vcpkg.cmake" "vcpkg"
Need "$Cuda\bin\nvcc.exe" "CUDA Toolkit (nvcc.exe)"
$name = "PearlMiner"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
Need $vswhere "vswhere (Visual Studio Installer)"
$vs = & $vswhere -products * -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio with the C++ tools not found" }

$extra = @()
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
    $ninja = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter ninja.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $ninja) { throw "ninja not found (winget install Ninja-build.Ninja)" }
    $extra += $ninja.DirectoryName
}
$cmakeDir = "$env:ProgramFiles\CMake\bin"
if (Test-Path $cmakeDir) { $extra += $cmakeDir }
$env:PATH = (($extra + @("$Cuda\bin", $env:PATH)) -join ";")
$env:CUDA_PATH = $Cuda

if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }

$fwd = { param($p) $p -replace '\\', '/' }
$embed = if ($NoHandCubin) { "OFF" } else { "ON" }
$configure = "cmake -S . -B `"$BuildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release " +
    "-DCMAKE_TOOLCHAIN_FILE=`"$(& $fwd $Vcpkg)/scripts/buildsystems/vcpkg.cmake`" -DVCPKG_TARGET_TRIPLET=x64-windows-static " +
    "-DTOR_BUNDLE_DIR=`"$(& $fwd $TorBundle)`" `"-DCMAKE_CUDA_ARCHITECTURES=$Archs`" " +
    "-DCMAKE_CUDA_COMPILER=`"$(& $fwd $Cuda)/bin/nvcc.exe`" -DPEARL_EMBED_HAND_CUBIN=$embed"
$cmd = "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && $configure && cmake --build `"$BuildDir`" --target PearlMiner"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "build failed" }

$exe = Get-Item "$BuildDir\$name.exe"
$hash = (Get-FileHash $exe.FullName -Algorithm SHA256).Hash.ToLower()
"{0}  {1:N1} MB" -f $exe.FullName, ($exe.Length / 1MB)
"SHA-256 $hash"
"$hash  $name.exe" | Set-Content -Encoding ascii "$BuildDir\$name.exe.sha256"
