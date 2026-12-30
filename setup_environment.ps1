$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create the virtual environment.' }
}

$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$projectDependencies = if (Test-Path -LiteralPath 'requirements.lock.txt') { 'requirements.lock.txt' } else { 'requirements.txt' }
if (Get-Command uv -ErrorAction SilentlyContinue) {
    # The PyTorch index also hosts older NumPy builds. Let uv look for the pinned version on PyPI too.
    uv pip install --python $projectPython --index-strategy unsafe-best-match -r $projectDependencies
} else {
    & $projectPython -m ensurepip --upgrade
    & $projectPython -m pip install -r $projectDependencies
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }

& $projectPython -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable')"
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed.' }
