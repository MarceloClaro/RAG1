Param()
# Cria venv e instala dependências
if (-not (Test-Path .\.venv)) { py -3.10 -m venv .venv }
. .\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e .
Write-Host "Ambiente pronto. Ative com: .\.venv\Scripts\Activate.ps1"