@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" ".\painel_inicio.py"
) else (
    python ".\painel_inicio.py"
)

endlocal
