<#
  build.ps1 - builds chessical.exe from chessical.cpp with g++ (MSYS2 UCRT64)

  One exe holds the engine compiled for 4 CPU levels (x86-64, x86-64-v2, x86-64-v3, x86-64-v3 + PEXT); the
  fastest one the CPU can run is picked at start-up. By default the build is profile-guided (PGO): an
  instrumented engine first searches the bench positions, then the final engine is compiled with that
  profile. Same search results, 5-10% faster. If chessical.ico lies next to this script, it becomes the icon
  of chessical.exe.

    .\build.ps1              profile-guided build (about 2 minutes)
    .\build.ps1 -NoPgo       single compile (about 15 seconds)
    .\build.ps1 -Verify      afterwards prove the exact scores: "verify 7 3 0", about a minute and a half

  If running scripts is disabled on this PC:   powershell -ExecutionPolicy Bypass -File build.ps1
#>
param(
    [switch]$NoPgo,
    [switch]$Verify,
    [string]$CompilerBin = "C:\msys64\ucrt64\bin"
)

$root = $PSScriptRoot
$source = Join-Path $root "chessical.cpp"
$target = Join-Path $root "chessical.exe"
if (-not (Test-Path $source)) { Write-Host "chessical.cpp not found next to build.ps1" -ForegroundColor Red; exit 1 }
if (Test-Path (Join-Path $CompilerBin "g++.exe")) { $env:PATH = "$CompilerBin;$env:PATH" }
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    Write-Host "g++ not found. Install MSYS2, then in the 'MSYS2 UCRT64' shell: pacman -S mingw-w64-ucrt-x86_64-gcc" -ForegroundColor Red
    Write-Host "(or pass -CompilerBin <folder that contains g++.exe>)" -ForegroundColor Red
    exit 1
}

# build in a temporary folder: profile data (.gcda) and intermediate files stay out of the project
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("chessical-build-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $work | Out-Null
Copy-Item $source $work
$flags = @("-std=c++20", "-O3", "-DNDEBUG", "-static", "-pthread")

function Invoke-Compiler([string[]]$extra) {
    & g++ @flags @extra chessical.cpp @icon -o chessical.exe
    if ($LASTEXITCODE -ne 0) { throw "g++ failed (exit code $LASTEXITCODE)" }
}

$ok = $false
Push-Location $work
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $icon = @()   # optional: without chessical.ico the engine is the same, only without a picture
    $iconFile = Join-Path $root "chessical.ico"
    if ((Test-Path $iconFile) -and (Get-Command windres -ErrorAction SilentlyContinue)) {
        Copy-Item $iconFile .
        Set-Content icon.rc '1 ICON "chessical.ico"' -Encoding Ascii
        & windres icon.rc -O coff -o icon.o
        if ($LASTEXITCODE -ne 0) { throw "windres failed (exit code $LASTEXITCODE)" }
        $icon = @("-Wl,icon.o")   # as a linker option: a second input file would rename the profile data
    }
    if ($NoPgo) {
        Write-Host "compiling (no PGO) ..."
        Invoke-Compiler @()
    }
    else {
        Write-Host "1/3 compiling the instrumented engine ..."
        Invoke-Compiler @("-fprofile-generate", "-fprofile-update=atomic")
        Write-Host "2/3 training run (bench positions, the playing search and the one that checks it, 1 and 4 threads) ..."
        "setoption name Threads value 1`nbench 9 checker`nbench 7 all checker`nsetoption name Threads value 4`nbench 8 checker`nsetoption name Threads value 1`nbench 14 all`nsetoption name Threads value 4`nbench 13`nquit`n" | .\chessical.exe | Out-Null
        if (-not (Test-Path "chessical.gcda")) { throw "the training run wrote no profile data (chessical.gcda)" }
        Write-Host "3/3 compiling the optimized engine ..."
        Invoke-Compiler @("-fprofile-use", "-fprofile-partial-training", "-Werror=missing-profile")
    }
    Copy-Item chessical.exe $target -Force
    $ok = $true
    Write-Host ("built {0} in {1:N0} s" -f $target, $sw.Elapsed.TotalSeconds)
}
catch { Write-Host "BUILD FAILED: $_" -ForegroundColor Red }
finally {
    Pop-Location
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
}
if (-not $ok) { exit 1 }

# quick check. With 1 thread the node count is deterministic: it only changes when the search code changes.
"setoption name Threads value 1`nbench 8`nquit`n" | & $target | Select-String "^Chessical|^bench:" | ForEach-Object { Write-Host $_.Line }
if ($Verify) {
    Write-Host "verify 7 3 0: 44 positions, every iteration against an independent reference search ..."
    "verify 7 3 0`nquit`n" | & $target | Select-String "^FAIL|^verify:" | ForEach-Object { Write-Host $_.Line }
}
