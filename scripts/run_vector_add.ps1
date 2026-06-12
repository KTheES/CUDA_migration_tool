$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

if (Get-Command python -ErrorAction SilentlyContinue) {
    python -m cuda_auto_optimizer.cli tune --config .\configs\vector_add.json
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 -m cuda_auto_optimizer.cli tune --config .\configs\vector_add.json
} else {
    throw "Python 3 was not found on PATH."
}
