"""Script kiểm tra tay cho core/cell_readers.py — chạy read_page() thật trên
trang 1 của PDF mẫu, in ra toàn bộ 14 cột mỗi hàng để đối chiếu bằng mắt với
ảnh gốc (tests/_manual_check_output/page_1_overlay.png).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pdf_pipeline import convert_pdf_to_images, prescan_column_structure, compute_page_layout
from core.ocr_engine import OcrEngine
from core.cell_readers import read_page

PDF_PATH = Path(__file__).parent / "KVBH.pdf"

COL_NAMES = [
    "STT", "Họ và tên", "Ngày sinh", "Nam", "Nữ", "CCCD", "Dân tộc",
    "Thường trú", "Tạm trú", "Nơi ở hiện tại", "ĐBQH", "Tỉnh/TP", "Xã/Phường", "Ghi chú",
]


def main():
    print("Convert PDF sang ảnh...")
    images = convert_pdf_to_images(str(PDF_PATH))
    col_global, all_lines_per_page = prescan_column_structure(images)
    y_lines, x_lines = all_lines_per_page[0]
    img_h = images[0].size[1]

    row_boundaries, col_boundaries, col_src = compute_page_layout(
        y_lines, x_lines, col_global, img_h, page_num=1
    )
    print(f"col_src: {col_src}, {len(row_boundaries) - 1} khoảng hàng trên trang 1")

    print("\nKhởi tạo OcrEngine...")
    engine = OcrEngine()

    print("\nĐọc toàn bộ trang 1 (read_page)...")
    t0 = time.time()
    rows = read_page(engine, images[0], row_boundaries, col_boundaries)
    print(f"Xong sau {time.time() - t0:.1f}s — {len(rows)} hàng dữ liệu (đã tự lọc header)\n")

    for i, row in enumerate(rows, start=1):
        print(f"--- Hàng {i} ---")
        for ci, name in enumerate(COL_NAMES):
            cell = row.cells[ci]
            if cell.text.strip():
                print(f"  {name:16s}: {cell.text!r:40s} conf={cell.confidence:.2f}")


if __name__ == "__main__":
    main()
