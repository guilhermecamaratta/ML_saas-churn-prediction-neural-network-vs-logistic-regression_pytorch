$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Não foi possível criar o ambiente virtual.' }
}

$pythonProjeto = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$dependenciasProjeto = if (Test-Path -LiteralPath 'requirements.lock.txt') { 'requirements.lock.txt' } else { 'requirements.txt' }
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $pythonProjeto -r $dependenciasProjeto
} else {
    & $pythonProjeto -m ensurepip --upgrade
    & $pythonProjeto -m pip install -r $dependenciasProjeto
}
if ($LASTEXITCODE -ne 0) { throw 'A instalação das dependências falhou.' }

& $pythonProjeto -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'indisponivel')"
if ($LASTEXITCODE -ne 0) { throw 'A verificação do ambiente falhou.' }
