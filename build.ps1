param(
    [string]$BuildType = "Release",
    [string]$VsDir = "",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$ProjectDir = $PSScriptRoot
$BuildDir = Join-Path $ProjectDir "build"

# Auto-detect Visual Studio installation via vswhere.exe if -VsDir is not provided
if ([string]::IsNullOrWhiteSpace($VsDir)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $VsDir = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
    }
}

if ([string]::IsNullOrWhiteSpace($VsDir)) {
    foreach ($edition in @("Community", "Professional", "Enterprise", "BuildTools")) {
        $candidate = Join-Path $env:ProgramFiles "Microsoft Visual Studio\2022\$edition"
        if (Test-Path (Join-Path $candidate "VC\Auxiliary\Build\vcvars64.bat")) {
            $VsDir = $candidate
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($VsDir) -or -not (Test-Path $VsDir)) {
    throw "Visual Studio with C++ tools not found. Pass -VsDir <path> manually or install Visual Studio C++ Build Tools."
}

$Vcvars = Join-Path $VsDir "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $Vcvars)) { throw "vcvars64.bat not found at $Vcvars" }

# Prefer VS-bundled CMake/Ninja, falling back to PATH if installed standalone
$Cmake = Join-Path $VsDir "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if (-not (Test-Path $Cmake)) {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd) { $Cmake = $cmd.Source } else { throw "cmake.exe not found in Visual Studio or PATH." }
}

$Ninja = Join-Path $VsDir "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if (-not (Test-Path $Ninja)) {
    $cmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($cmd) { $Ninja = $cmd.Source } else { throw "ninja.exe not found in Visual Studio or PATH." }
}

Write-Host "Using Visual Studio: $VsDir" -ForegroundColor Cyan

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

# Run CMake configure + Ninja build inside MSVC x64 developer environment
# Set VSLANG=1033 so Ninja cleanly recognizes MSVC /showIncludes prefix on non-English Windows
$cmd = "set VSLANG=1033 && call `"$Vcvars`" >nul && `"$Cmake`" -S `"$ProjectDir`" -B `"$BuildDir`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$Ninja`" -DCMAKE_BUILD_TYPE=$BuildType -DCMAKE_CXX_COMPILER=cl && `"$Cmake`" --build `"$BuildDir`""
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Build succeeded: $(Join-Path $BuildDir 'fetal_ecg.exe')" -ForegroundColor Green
