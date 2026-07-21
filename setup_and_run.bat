@echo off
REM Chạy một lệnh duy nhất trên Windows: tạo venv (neu chua co), cai thu vien lan dau,
REM tro poppler dong goi san, khoi dong server, tu mo trinh duyet.
cd /d "%~dp0"

set VENV_DIR=.venv
set CONVERTTOOL_POPPLER_PATH=%cd%\vendor\poppler\win

if not exist "%VENV_DIR%" (
    echo [setup] Chua co moi truong - dang tao venv lan dau...
    python -m venv "%VENV_DIR%"
    "%VENV_DIR%\Scripts\pip.exe" install --upgrade pip
    "%VENV_DIR%\Scripts\pip.exe" install -r requirements.txt
) else (
    echo [setup] Da co moi truong san, bo qua buoc cai.
)

echo [setup] Dang khoi dong ConvertTool...
"%VENV_DIR%\Scripts\python.exe" -c "import torch; print('[setup] Thiet bi: GPU (CUDA)' if torch.cuda.is_available() else '[setup] Thiet bi: CPU')"

start "" http://localhost:8000
"%VENV_DIR%\Scripts\uvicorn.exe" app.app:app --host 127.0.0.1 --port 8000

pause
