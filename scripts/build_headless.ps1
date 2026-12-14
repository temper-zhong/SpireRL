param([switch]$FeaturesOnly)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$simSource = Join-Path $projectRoot 'runtime/sts_lightspeed'
$buildDir = Join-Path $simSource 'build'
$toolsDir = Join-Path $projectRoot 'runtime/headless-tools'
$compiler = Join-Path $toolsDir 'llvm-mingw-20261117-ucrt-x86_64/bin'
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
$packages = Join-Path $toolsDir 'python'
$cmake = Join-Path $packages 'cmake/data/bin/cmake.exe'
$ninja = Join-Path $packages 'bin/ninja.exe'
$pybind = Join-Path $packages 'pybind11/share/cmake/pybind11'
$commit = '482b3ef29c93746ada7d6fd0fd16885d7cc30b1f'

if ((git -C $simSource rev-parse HEAD) -ne $commit) {
    throw "Expected sts_lightspeed revision $commit in $simSource"
}
foreach ($required in @($cmake, $ninja, $pybind, $compiler, $python)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing build prerequisite $required" }
}
$pythonBase = & $python -c 'import sys; print(sys.base_prefix)'
if ($LASTEXITCODE -ne 0) { throw 'Unable to locate the Python headers and import library' }
$env:Path = "$compiler;$env:Path"
$configure = @('-S', (Join-Path $PSScriptRoot 'headless_build'), '-B', $buildDir, '-G', 'Ninja',
    "-DSTS_SOURCE=$simSource", '-DCMAKE_BUILD_TYPE=Release', "-DCMAKE_MAKE_PROGRAM=$ninja",
    "-DCMAKE_CXX_COMPILER=$compiler/clang++.exe", "-DPython_EXECUTABLE=$python",
    "-DPython_ROOT_DIR=$pythonBase", "-Dpybind11_DIR=$pybind")
& $cmake @configure
if ($LASTEXITCODE -ne 0) { throw 'Simulator configuration failed' }
if ($FeaturesOnly) {
    & $cmake --build $buildDir --target sts_features --parallel 1
} else {
    & $cmake --build $buildDir --parallel 6
}
if ($LASTEXITCODE -ne 0) { throw 'Simulator compilation failed' }
foreach ($dll in @('libc++.dll', 'libunwind.dll', 'libwinpthread-1.dll')) {
    $source = Join-Path $compiler $dll
    if ($FeaturesOnly -and (Test-Path -LiteralPath (Join-Path $buildDir $dll))) { continue }
    if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $buildDir -Force }
}
& $python -B -c "import sys; sys.path.insert(0, sys.argv[1]); import sts_features" $buildDir
if ($LASTEXITCODE -ne 0) { throw 'The compiled CPU feature encoder could not be imported' }
if ($FeaturesOnly) { return }
& $python (Join-Path $projectRoot 'headless.py') check
if ($LASTEXITCODE -ne 0) { throw 'The compiled simulator could not be imported' }
