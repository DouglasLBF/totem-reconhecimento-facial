Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$srcPath = Join-Path $root "src"

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Nao encontrei o Python da venv em .venv\Scripts\python.exe"
}

function Copy-CommonResourcesToApp {
    param(
        [Parameter(Mandatory = $true)]
        [string]$AppDistDir
    )

    New-Item -ItemType Directory -Path $AppDistDir -Force | Out-Null

    $commonPaths = @(".env", ".env.example", "models", "assets")
    foreach ($rel in $commonPaths) {
        $source = Join-Path $root $rel
        if (Test-Path $source) {
            Copy-Item -Path $source -Destination $AppDistDir -Recurse -Force
        }
    }

    # Estrutura minima para fotos/capturas e logs no ambiente final.
    New-Item -ItemType Directory -Path (Join-Path $AppDistDir "data\faces") -Force | Out-Null
}

Write-Host "Instalando/atualizando PyInstaller..."
& $venvPython -m pip install --upgrade pyinstaller

Write-Host "Limpando builds antigos..."
Remove-Item -Recurse -Force "$root\build" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$root\dist" -ErrorAction SilentlyContinue

Write-Host "Gerando executavel do Totem..."
& $venvPython -m PyInstaller --noconfirm --windowed --onedir --paths $srcPath --name TotemFacial run_totem.py
Copy-CommonResourcesToApp -AppDistDir (Join-Path $root "dist\TotemFacial")

Write-Host "Gerando executavel do Cadastro..."
& $venvPython -m PyInstaller --noconfirm --windowed --onedir --paths $srcPath --name CadastroFacial cadastro.py
Copy-CommonResourcesToApp -AppDistDir (Join-Path $root "dist\CadastroFacial")

Write-Host "Gerando executavel do Painel de Inicio..."
& $venvPython -m PyInstaller --noconfirm --windowed --onedir --name PainelInicio painel_inicio.py
Copy-CommonResourcesToApp -AppDistDir (Join-Path $root "dist\PainelInicio")

Write-Host "Build concluido. Executaveis em dist/."
Write-Host "- dist/TotemFacial/TotemFacial.exe"
Write-Host "- dist/CadastroFacial/CadastroFacial.exe"
Write-Host "- dist/PainelInicio/PainelInicio.exe"
Write-Host "Recursos copiados automaticamente: .env, .env.example, models/, assets/, data/faces/."
