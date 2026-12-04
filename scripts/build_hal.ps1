<#
.SYNOPSIS
    Build libxdna_hal.dll (native Windows port). Mirrors scripts/build_hal.sh.
.DESCRIPTION
    Compiles src/xdna_combined.c (which #includes xdna_hal.c + lfm3_so4_engine.c)
    against the Windows HRX/Loom SDK (IREE HAL + libamdf over MCDM/KMT).

    Toolchain: clang-cl (LLVM/Clang) is REQUIRED. The engine relies on GNU-style
    OpenMP forms (size_t loop indices, collapse(2)) and GCC-style vector casts
    (__m512bh <-> __m512i) that MSVC cl.exe rejects. clang-cl compiles them as-is
    with -openmp/libomp. See docs/PORT-WINDOWS.md.
.EXAMPLE
    ./scripts/build_hal.ps1
.EXAMPLE
    ./scripts/build_hal.ps1 -IreeHeadersDir C:\src\hrx-system\runtime\src -IreeLib .\.venv\Scripts\iree.dll
#>
param(
    [string]$IreeHeadersDir = $env:IREE_HEADERS_DIR,
    [string]$IreeLib        = $env:IREE_LIB,
    [string]$AmdfLib        = $env:AMDF_LIB,
    [string]$LibOmpLib      = $env:LIBOMP_LIB,
    [string]$ClangCl        = $env:CLANG_CL,
    [string]$DefFile        = "",
    [string]$OutDll         = "libxdna_hal.dll",
    [string]$BuildDir       = ""
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $RootDir
try {

if (-not $BuildDir) { $BuildDir = Join-Path $RootDir "build" }
New-Item -ItemType Directory -Force $BuildDir | Out-Null

# --- MSVC environment (dumpbin/lib + link.exe + system libs) -----------------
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

# --- Locate IREE C headers (iree/hal, iree/async) -----------------------------
if (-not $IreeHeadersDir) {
    foreach ($c in @(
        "$RootDir\hrx-headers\runtime\src",
        "$RootDir\..\xdna-engine\hrx-headers\runtime\src",
        "$RootDir\.venv\Lib\site-packages\hrx_loom\runtime\src")) {
        if (Test-Path (Join-Path $c "iree\hal")) { $IreeHeadersDir = $c; break }
    }
}
if (-not $IreeHeadersDir -or -not (Test-Path (Join-Path $IreeHeadersDir "iree\hal"))) {
    throw "IREE C headers not found (iree/hal/api.h). Set IREE_HEADERS_DIR to the hrx-system runtime/src headers."
}

# --- Locate the Windows iree runtime (DLL or import lib) --------------------
if (-not $IreeLib) {
    # Explicit file candidates first (fast), then a recursive .venv glob.
    foreach ($c in @(
        (Join-Path $RootDir "iree.lib"),
        (Join-Path $RootDir "iree.dll"),
        "C:\src\_htr-build\iree.lib",
        (Join-Path $env:USERPROFILE "loom\.venv\Scripts\iree.dll"),
        (Join-Path $env:USERPROFILE "loom\.venv\Scripts\iree.lib"))) {
        if ($c -and (Test-Path $c)) { $IreeLib = $c; break }
    }
}
if (-not $IreeLib) {
    foreach ($venv in @((Join-Path $RootDir ".venv"), (Join-Path $env:USERPROFILE "loom\.venv"))) {
        if (Test-Path $venv) {
            $hit = Get-ChildItem -Path $venv -Recurse -Include "iree.dll","libiree.dll","iree.lib" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($hit) { $IreeLib = $hit.FullName; break }
        }
    }
}
if (-not $IreeLib -or -not (Test-Path $IreeLib)) {
    throw "Windows iree runtime not found. Install 'hrx-loom' in .venv or set IREE_LIB to iree.dll / iree.lib."
}

# Resolve to an import library. If given a .dll, synthesize a .lib with dumpbin+lib.
$ireeDllForStage = $null
if ($IreeLib.ToLower().EndsWith(".dll")) {
    $ireeDllForStage = $IreeLib
    $ireeDef = Join-Path $BuildDir "iree.def"
    $ireeImpLib = Join-Path $BuildDir "iree.lib"
    if (-not (Test-Path $ireeImpLib)) {
        $dump = & dumpbin /nologo /exports $IreeLib
        $names = New-Object System.Collections.Generic.List[string]
        foreach ($line in $dump) {
            if ($line -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+([A-Za-z_][A-Za-z0-9_@?$]*)\s*$') { $names.Add($matches[1]) }
        }
        if ($names.Count -eq 0) { throw "dumpbin produced no exports for $IreeLib" }
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.AppendLine("LIBRARY " + [IO.Path]::GetFileNameWithoutExtension($IreeLib))
        [void]$sb.AppendLine("EXPORTS")
        foreach ($n in $names) { [void]$sb.AppendLine($n) }
        Set-Content -Path $ireeDef -Value $sb.ToString() -Encoding ASCII
        & lib /nologo "/def:$ireeDef" /machine:x64 "/out:$ireeImpLib"
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ireeImpLib)) { throw "failed to build import lib $ireeImpLib" }
    }
    $IreeLibResolved = $ireeImpLib
} else {
    $IreeLibResolved = $IreeLib
}

# --- Locate libamdf (loaded by iree at runtime; bundle next to the DLL) ------
if (-not $AmdfLib) {
    $search = @((Join-Path $RootDir ".venv"), "C:\Program Files\AMD")
    foreach ($root in $search) {
        if (Test-Path $root) {
            $hit = Get-ChildItem -Path $root -Recurse -Include "libamdf.dll","amdf.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($hit) { $AmdfLib = $hit.FullName; break }
        }
    }
}

# --- Locate libomp (clang-cl OpenMP runtime) ---------------------------------
if (-not $LibOmpLib) {
    foreach ($c in @("C:\Program Files\LLVM\lib\libomp.lib", "C:\Program Files (x86)\LLVM\lib\libomp.lib")) {
        if (Test-Path $c) { $LibOmpLib = $c; break }
    }
}
if (-not $LibOmpLib -or -not (Test-Path $LibOmpLib)) {
    throw "libomp.lib not found. Install LLVM (Clang) for Windows or set LIBOMP_LIB."
}
$LibOmpDll = Join-Path (Split-Path -Parent (Split-Path -Parent $LibOmpLib)) "bin\libomp.dll"

# --- Locate clang-cl ---------------------------------------------------------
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
    throw "clang-cl not found. Install LLVM (Clang) for Windows or set CLANG_CL. (cl.exe cannot build this engine: GNU OpenMP + bf16 vector casts.)"
}

if (-not $DefFile) { $DefFile = Join-Path $RootDir "scripts\xdna_hal.def" }
if (-not (Test-Path $DefFile)) { throw "export .def not found: $DefFile" }

$SrcFile = Join-Path $RootDir "src\xdna_combined.c"
$SrcDir  = Join-Path $RootDir "src"
$OutPath = Join-Path $RootDir $OutDll

Write-Host "Building $OutDll with clang-cl"
Write-Host "  CLANG_CL         = $ClangCl"
Write-Host "  IREE_HEADERS_DIR = $IreeHeadersDir"
Write-Host "  IREE_LIB         = $IreeLibResolved"
Write-Host "  LIBOMP_LIB       = $LibOmpLib"
Write-Host "  AMDF_LIB         = $(if ($AmdfLib) { $AmdfLib } else { '<bundled at runtime>' })"

$avx = @(
    "-mavx512f","-mavx512bw","-mavx512dq","-mavx512vl","-mavx512vnni","-mavx512bf16",
    "-mavx512vbmi","-mavx512vbmi2","-mavx512bitalg","-mavx512vpopcntdq","-mavx512ifma","-mavx512cd",
    "-mclflushopt","-mfma"
)
$compile = @("/LD","/nologo","/O2","/openmp","/D_CRT_SECURE_NO_WARNINGS",
             "/DIREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl",
             "/I$IreeHeadersDir","/I$SrcDir") + $avx
$link = @("/link","/DEF:$DefFile",$IreeLibResolved,"advapi32.lib","ole32.lib","shell32.lib",$LibOmpLib)

& $ClangCl @compile $SrcFile "/Fe:$OutPath" @link
if ($LASTEXITCODE -ne 0) { throw "clang-cl failed ($LASTEXITCODE)" }

# --- Stage native DLLs next to libxdna_hal.dll (loader search order) ----------
foreach ($lib in @($ireeDllForStage, $AmdfLib, $LibOmpDll)) {
    if ($lib -and (Test-Path $lib)) {
        $dest = Join-Path $RootDir (Split-Path -Leaf $lib)
        if ((Resolve-Path $lib).Path -ne (Join-Path $RootDir (Split-Path -Leaf $lib))) {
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
