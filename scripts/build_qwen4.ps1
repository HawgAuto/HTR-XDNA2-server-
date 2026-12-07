<#
.SYNOPSIS
    Build libqwen4_so4.dll (native Windows port of the Qwen4-35B-A3B engine).
.DESCRIPTION
    Compiles src/qwen4_so4_engine.c + src/qwen4_ple_ssd.c into one DLL against
    the Windows HRX/Loom SDK (libxdna_hal.dll + iree.dll + statically linked libamdf).
    Toolchain: clang-cl (LLVM/Clang) is REQUIRED; MSVC cl.exe rejects GNU
    OpenMP loop forms and GCC-style vector casts.
.EXAMPLE
    ./scripts/build_qwen4.ps1
#>
param(
    [string]$XdnaDll     = $env:XDNA_HAL_DLL,
    [string]$LibOmpLib   = $env:LIBOMP_LIB,
    [string]$ClangCl     = $env:CLANG_CL,
    [string]$DefFile     = "",
    [string]$OutDll      = "libqwen4_so4.dll",
    [string]$BuildDir    = ""
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $RootDir
try {

if (-not $BuildDir) { $BuildDir = Join-Path $RootDir "build" }
New-Item -ItemType Directory -Force $BuildDir | Out-Null

# --- MSVC environment (dumpbin + lib) ---------------------------------------
function Import-VcVars([string]$vcvars) {
    $lines = & cmd /c "call `"$vcvars`" >nul 2>&1 && set"
    foreach ($ln in $lines) {
        $i = $ln.IndexOf('=')
        if ($i -gt 0) {
            [Environment]::SetEnvironmentVariable($ln.Substring(0, $i), $ln.Substring($i + 1), 'Process')
        }
    }
}
$vcvars = $null
foreach ($v in @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat")) {
    if (Test-Path $v) { $vcvars = $v; break }
}
if ($vcvars) { Import-VcVars $vcvars } else { Write-Host "WARN: vcvars64.bat not found; relying on existing MSVC env." }

# --- Locate libomp ----------------------------------------------------------
if (-not $LibOmpLib) {
    foreach ($c in @("C:\Program Files\LLVM\lib\libomp.lib", "C:\Program Files (x86)\LLVM\lib\libomp.lib")) {
        if (Test-Path $c) { $LibOmpLib = $c; break }
    }
}
if (-not $LibOmpLib -or -not (Test-Path $LibOmpLib)) {
    throw "libomp.lib not found. Install LLVM (Clang) for Windows or set LIBOMP_LIB."
}
$LibOmpDll = Join-Path (Split-Path -Parent (Split-Path -Parent $LibOmpLib)) "bin\libomp.dll"

# --- Locate clang-cl --------------------------------------------------------
if (-not $ClangCl) {
    $cmd = Get-Command clang-cl -ErrorAction SilentlyContinue
    if ($cmd) { $ClangCl = $cmd.Source }
    else {
        foreach ($c in @("C:\Program Files\LLVM\bin\clang-cl.exe", "C:\Program Files (x86)\LLVM\bin\clang-cl.exe")) {
            if (Test-Path $c) { $ClangCl = $c; break }
        }
    }
}
if (-not $ClangCl -or -not (Test-Path $ClangCl)) {
    throw "clang-cl not found. Install LLVM (Clang) for Windows or set CLANG_CL."
}

# --- Locate libxdna_hal.dll (Windows NPU HAL) -------------------------------
if (-not $XdnaDll) {
    foreach ($c in @(
        (Join-Path $RootDir "libxdna_hal.dll"),
        (Join-Path $env:USERPROFILE "loom\.venv\Scripts\libxdna_hal.dll"))) {
        if ($c -and (Test-Path $c)) { $XdnaDll = $c; break }
    }
}
if (-not $XdnaDll -or -not (Test-Path $XdnaDll)) {
    throw "libxdna_hal.dll not found. Run scripts/build_hal.ps1 first or set XDNA_HAL_DLL."
}

# --- Import library for libxdna_hal.dll -------------------------------------
$XdnaImpLib = Join-Path $BuildDir "libxdna_hal.lib"
if (-not (Test-Path $XdnaImpLib)) {
    $dump = & dumpbin /nologo /exports $XdnaDll
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($line in $dump) {
        if ($line -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+([A-Za-z_][A-Za-z0-9_@?$]*)\s*$') { $names.Add($matches[1]) }
    }
    if ($names.Count -eq 0) { throw "dumpbin produced no exports for $XdnaDll" }
    $def = Join-Path $BuildDir "libxdna_hal.def"
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("LIBRARY libxdna_hal")
    [void]$sb.AppendLine("EXPORTS")
    foreach ($n in $names) { [void]$sb.AppendLine($n) }
    Set-Content -Path $def -Value $sb.ToString() -Encoding ASCII
    & lib /nologo "/def:$def" /machine:x64 "/out:$XdnaImpLib"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $XdnaImpLib)) { throw "failed to build import lib $XdnaImpLib" }
}

if (-not $DefFile) { $DefFile = Join-Path $RootDir "scripts\qwen4_so4.def" }
if (-not (Test-Path $DefFile)) { throw "export .def not found: $DefFile" }

$Src1 = Join-Path $RootDir "src\qwen4_so4_engine.c"
$Src2 = Join-Path $RootDir "src\qwen4_ple_ssd.c"
$SrcDir = Join-Path $RootDir "src"
$OutPath = Join-Path $RootDir $OutDll

Write-Host "Building $OutDll with clang-cl"
Write-Host "  CLANG_CL    = $ClangCl"
Write-Host "  XDNA_HAL    = $XdnaDll"
Write-Host "  LIBOMP_LIB  = $LibOmpLib"

$avx = @(
    "-mavx512f","-mavx512bw","-mavx512dq","-mavx512vl","-mavx512vnni","-mavx512bf16",
    "-mavx512vbmi","-mavx512vbmi2","-mavx512bitalg","-mavx512vpopcntdq","-mavx512ifma","-mavx512cd",
    "-mclflushopt","-mfma"
)
$compile = @("/LD","/nologo","/O2","/openmp","/D_CRT_SECURE_NO_WARNINGS","/I$SrcDir") + $avx
$link = @("/link","/DEF:$DefFile",$XdnaImpLib,"advapi32.lib","ole32.lib","shell32.lib",$LibOmpLib)

& $ClangCl @compile $Src1 $Src2 "/Fe:$OutPath" @link
if ($LASTEXITCODE -ne 0) { throw "clang-cl failed ($LASTEXITCODE)" }

# --- Stage native DLLs next to libqwen4_so4.dll (loader search order) -------
foreach ($lib in @($XdnaDll, $LibOmpDll)) {
    if ($lib -and (Test-Path $lib)) {
        $dest = Join-Path $RootDir (Split-Path -Leaf $lib)
        $srcFull = (Resolve-Path $lib).Path
        if ($srcFull -ne $dest) {
            Copy-Item -LiteralPath $lib -Destination $dest -Force
            Write-Host "  staged $(Split-Path -Leaf $lib)"
        }
    }
}

$size = (Get-Item $OutPath).Length / 1MB
Write-Host ("Built: {0} ({1:N1} MiB)" -f $OutDll, $size)

} finally {
    Pop-Location
}