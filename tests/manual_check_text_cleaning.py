"""Script kiểm tra tay cho core/text_cleaning.py — áp dụng lên đúng kết quả
OCR thô đã lấy được từ manual_check_cell_readers.py (trang 1, KVBH.pdf) để
so sánh trước/sau cleaning.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.text_cleaning import clean_name, clean_date, clean_cccd, normalize_cccd_pattern, clean_ethnic

# Text thô lấy từ lần chạy manual_check_cell_readers.py gần nhất (không OCR
# lại — chỉ test tầng cleaning độc lập, nhanh, không cần model).
CASES = [
    # vietocr_mode=True vì Tên trong pipeline luôn qua VietOCR (batch_read_vietnamese)
    # — đúng thiết kế: bỏ qua bước tra vocab, chỉ áp dụng regex sửa lỗi + strip fragment rác.
    ("NGÔ THỊ NGÂN", True),
    ("TRẦN VĂN CHƯƠNG", True),
    ("TRẦN THỊ LAN ANH", True),
    ("BÙI TỐ HÀO", True),  # đúng phải là BÙI TÔ HẢO — VietOCR đọc lệch dấu, không thuộc phạm vi sửa của module này
    ("NGUYỄN THỊ HIỀN", True),
    ("NGUYỄN BÁ PHƯỚC TÂN 1", True),  # có số rác cuối, phải bị strip
    ("ĐỖ VIẾT HOÀN", True),
    ("PHẠM THỊ NHUNG", True),
    ("HUỲNH THANH PHƯƠNG", True),
]

DATE_CASES = ["6/08/1980", "13/04/1979", "13/06/2004", "28/02/1965", "21/01/1988"]

CCCD_CASES = ["030xxxxxx583", "036xxxxxX534", "075xxxxxx022", "046xxxxxx074"]

ETHNIC_CASES = ["Kinh", "Kinl", "Muong", "Kính"]

print("=== Tên ===")
for text, viet_mode in CASES:
    cleaned = clean_name(text, vietocr_mode=viet_mode)
    marker = " (KHÔNG ĐỔI)" if cleaned == text else " (ĐÃ SỬA)"
    print(f"  {text!r:35s} -> {cleaned!r}{marker}")

print("\n=== Ngày sinh ===")
for text in DATE_CASES:
    cleaned = clean_date(text)
    marker = " (KHÔNG ĐỔI)" if cleaned == text else " (ĐÃ SỬA)"
    print(f"  {text!r:15s} -> {cleaned!r}{marker}")

print("\n=== CCCD ===")
for text in CCCD_CASES:
    c1 = clean_cccd(text)
    c2 = normalize_cccd_pattern(c1)
    print(f"  {text!r:18s} -> clean_cccd={c1!r:18s} -> normalize={c2!r}")

print("\n=== Dân tộc ===")
for text in ETHNIC_CASES:
    cleaned = clean_ethnic(text)
    print(f"  {text!r:10s} -> {cleaned!r}")
