# Builds tensorfold-native.exe for Windows on ARM (RTX Spark N1X, sm_121): TensorFold at scripts/config.sh's TF_REF plus
# patches\*.patch, the same tree the Linux image builds, without Docker or WSL. Kernels are embedded in the binary.
#
# Needs, in this PowerShell window (see the README's "Native Windows" section):
#   - the MSVC ARM64 environment (Visual Studio Build Tools 2022: vcvarsall.bat arm64)
#   - zig 0.17.0, git, and nvcc 13.2 or newer (-NativeFpDecode needs PTX ISA 9.2) on PATH, or -Nvcc
#
#   .\windows\build.ps1                      build into work\tensorfold
#   .\windows\build.ps1 -Xgrammar C:\src\xgrammar   also build tfgrammar.dll (structured output, required tool calls)
#   .\windows\build.ps1 -Clean               fetch and patch TensorFold again from scratch
param(
    [string]$Nvcc = 'nvcc.exe',
    [string]$Xgrammar = '',        # an xgrammar v0.2.8 checkout (git clone --branch v0.2.8 --recurse-submodules)
    [switch]$NativeFpDecode = $true,
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"

foreach ($tool in 'zig', 'git', 'cl') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not on PATH (see the README's Native Windows section)" }
}
$nvccPath = (Get-Command $Nvcc -ErrorAction SilentlyContinue).Source
if (-not $nvccPath) { throw "nvcc not found: pass -Nvcc C:\path\to\nvcc.exe" }

$src = Join-Path $Work 'tensorfold-src'
$log = Join-Path $Work 'build.log'
if ($Clean -and (Test-Path $src)) { Remove-Item -Recurse -Force $src }

if (-not (Test-Path "$src\.git")) {
    # LF line endings, or the patches do not apply
    git -c core.autocrlf=false init -q $src
    git -C $src config core.autocrlf false
    git -C $src remote add origin $Pins.TF_REPO
    git -C $src fetch -q --depth 1 origin $Pins.TF_REF
    if ($LASTEXITCODE) { throw "could not fetch $($Pins.TF_REF) from $($Pins.TF_REPO)" }
    git -C $src checkout -q --detach FETCH_HEAD
    if ((git -C $src rev-parse HEAD) -ne $Pins.TF_REF) { throw "TensorFold checkout is not $($Pins.TF_REF)" }
    foreach ($p in Get-ChildItem (Join-Path $Recipe 'patches\*.patch') | Sort-Object Name) {
        "applying $($p.Name)"
        git -C $src apply --check $p.FullName
        if ($LASTEXITCODE) { throw "$($p.Name) does not apply (are patches\*.patch LF? see .gitattributes)" }
        git -C $src apply $p.FullName
    }
}

$out = Join-Path $Work 'tensorfold'
$nfp = if ($NativeFpDecode) { 'true' } else { 'false' }
Push-Location $src
# zig prints progress on stderr; with 'Stop', Windows PowerShell 5.1 turns that into a terminating error
$ErrorActionPreference = 'Continue'
try {
    zig build "-Dnvcc=$nvccPath" -Dsm=121 -Doptimize=fast "-Dnative-fp-decode=$nfp" --prefix $out fatbins native *>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE) { throw "zig build failed (exit $LASTEXITCODE), see $log" }
    if ($Xgrammar) {
        zig build grammar "-Dxgrammar=$Xgrammar" -Doptimize=ReleaseFast --prefix $out *>&1 | Tee-Object -FilePath $log -Append
        if ($LASTEXITCODE) { throw "the grammar build failed (exit $LASTEXITCODE), see $log" }
    }
} finally { Pop-Location; $ErrorActionPreference = 'Stop' }

if (-not (Test-Path $Server)) { throw "no $Server after the build, see $log" }
"Built $Server (TensorFold $($Pins.TF_REF.Substring(0, 8)) + $(@(Get-ChildItem (Join-Path $Recipe 'patches\*.patch')).Count) patches)"
