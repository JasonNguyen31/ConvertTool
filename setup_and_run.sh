#!/usr/bin/env bash
# Chạy một lệnh duy nhất trên macOS: tạo venv (nếu chưa có), cài thư viện lần đầu,
# trỏ poppler đóng gói sẵn, khởi động server, tự mở trình duyệt.
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR=".venv"

if ! command -v pdftoppm >/dev/null 2>&1; then
  echo "[setup] Chưa tìm thấy poppler."
  if ! command -v brew >/dev/null 2>&1; then
    echo "[setup] LỖI: cần cài Homebrew trước (https://brew.sh), sau đó chạy lại script này."
    exit 1
  fi
  echo "[setup] Đang cài poppler qua Homebrew..."
  brew install poppler
fi
POPPLER_PATH="$(dirname "$(command -v pdftoppm)")"
echo "[setup] Poppler: $POPPLER_PATH"

if [ ! -d "$VENV_DIR" ]; then
  echo "[setup] Chưa có môi trường — đang tạo venv lần đầu..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install -r requirements.txt
else
  echo "[setup] Đã có môi trường sẵn, bỏ qua bước cài."
fi

export CONVERTTOOL_POPPLER_PATH="$POPPLER_PATH"

echo "[setup] Đang khởi động ConvertTool..."
"$VENV_DIR/bin/python" -c "
import torch
if torch.backends.mps.is_available():
    print('[setup] Thiết bị: GPU (Apple Silicon / MPS)')
elif torch.cuda.is_available():
    print('[setup] Thiết bị: GPU (CUDA)')
else:
    print('[setup] Thiết bị: CPU')
"

( sleep 2 && open "http://localhost:8000" ) &

"$VENV_DIR/bin/uvicorn" app.app:app --host 127.0.0.1 --port 8000
