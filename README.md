# ConvertTool — Lệnh chạy

## macOS

```bash
cd ConvertTool

# Dùng Python 3.11 (KHÔNG dùng 3.13 — pillow==10.2.0 bị ghim cứng cho vietocr
# không có sẵn wheel cho 3.13, cài sẽ lỗi build). Cài Python 3.11 trước nếu
# chưa có: brew install python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Xem các khu vực đã cấu hình sẵn
python main.py --list-regions

# Chạy convert — mặc định KHÔNG cần truyền --workers: tool tự kiểm tra CPU/RAM
# máy và tự chọn số tiến trình song song an toàn nhất (auto)
python main.py input/khuvuc15.pdf --region dong_nai_bien_hoa -o output/khuvuc15.xlsx

# Tự chỉ định số tiến trình song song (1-4) thay vì để tool tự chọn
python main.py input/khuvuc15.pdf --region dong_nai_bien_hoa -o output/khuvuc15.xlsx --workers 2

# Ép chạy tuần tự 1 tiến trình duy nhất (an toàn nhất, chậm nhất)
python main.py input/khuvuc15.pdf --region dong_nai_bien_hoa -o output/khuvuc15.xlsx --workers 1
```

Từ lần sau mở terminal mới, chỉ cần kích hoạt lại môi trường trước khi chạy:
```bash
cd ConvertTool
source .venv/bin/activate
```

## Windows

```bat
cd ConvertTool

:: Dùng Python 3.11 (không dùng 3.13 — xem lý do ở phần macOS)
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

python main.py --list-regions

python main.py input\khuvuc15.pdf --region dong_nai_bien_hoa -o output\khuvuc15.xlsx --poppler-path vendor\poppler\win

python main.py input\khuvuc15.pdf --region dong_nai_bien_hoa -o output\khuvuc15.xlsx --poppler-path vendor\poppler\win --workers 2
```

## Hoặc dùng script có sẵn

```bash
# macOS
./setup_and_run.sh

# Windows
setup_and_run.bat
```

## Ghi chú

- `--workers N` (N từ 1-4): tuỳ chọn, không bắt buộc. Không truyền cờ này = tool tự động chọn số tiến trình song song phù hợp theo cấu hình máy (CPU/RAM). Nếu tự chỉ định N vượt quá mức an toàn của máy, tool tự động hạ xuống và in cảnh báo rõ lý do.
- File PDF quá 50 trang: chỉ 50 trang đầu được xử lý, phần còn lại bị bỏ qua (có cảnh báo khi chạy).
- Kết quả trung gian theo từng trang được lưu tại `input/_job_<tên_pdf>/page_*.json` — tự dọn sạch mỗi lần chạy mới, không cần xoá tay.
