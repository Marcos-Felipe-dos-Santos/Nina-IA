@echo off
echo.
echo ============================================
echo   Nina IA - Instalador de Dependencias
echo ============================================
echo.

echo [1/4] Criando venv...
python -m venv venv
call venv\Scripts\activate

echo [2/4] Instalando o instalador uv...
python -m pip install uv

echo [3/4] Instalando dependencias com PyTorch CUDA 12.8...
uv pip install --torch-backend cu128 -r requirements.txt
if errorlevel 1 (
    echo A instalacao falhou. Veja a mensagem acima.
    pause
    exit /b 1
)

echo [4/4] Configurando ambiente...
if not exist .env copy .env.example .env
echo.
echo ============================================
echo   Instalacao concluida!
echo   Edite o arquivo .env com suas chaves.
echo   Execute: python main.py
echo ============================================
pause
