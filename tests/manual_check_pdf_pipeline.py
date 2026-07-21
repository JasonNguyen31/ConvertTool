"""
    Script kiểm tra tay (không phải unit test tự động) cho core/pdf_pipeline.py.
    Chạy: python tests/manual_check_pdf_pipeline.py
    Mục đích: xác nhận ở DPI 300 vẫn dò đủ 15 đường dọc / đúng số đường ngang
    như bản gốc DPI 500, bằng cách in số liệu VÀ xuất ảnh có vẽ đè đường kẻ
    detect được để xem trực quan.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core.pdf_pipeline import (
    NUM_COLS,
    convert_pdf_to_images,
    detect_line_boundaries,
    prescan_column_structure,
)

PDF_PATH = Path(__file__).parent / "KHUVUC1.pdf"
OUT_DIR = Path(__file__).parent / "_manual_check_output"


def draw_lines_overlay(img_pil, y_lines, x_lines, out_path):
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    for y in y_lines:
        cv2.line(img_bgr, (0, y), (img_bgr.shape[1], y), (0, 0, 255), 2)
    for x in x_lines:
        cv2.line(img_bgr, (x, 0), (x, img_bgr.shape[0]), (255, 0, 0), 2)
    cv2.imwrite(str(out_path), img_bgr)


def main():
    if not PDF_PATH.exists():
        print(f"Không tìm thấy {PDF_PATH}")
        return

    OUT_DIR.mkdir(exist_ok=True)

    print(f"Đang convert {PDF_PATH.name} sang ảnh (DPI 300)...")
    images = convert_pdf_to_images(str(PDF_PATH))
    print(f"Tổng số trang: {len(images)}")

    print("\nĐang dò đường kẻ + tính col_global (median)...")
    col_global, all_lines_per_page = prescan_column_structure(images)
    print(f"col_global ({len(col_global)} đường, kỳ vọng {NUM_COLS + 1}): {col_global}")

    print("\nChi tiết từng trang:")
    for i, (y_lines, x_lines) in enumerate(all_lines_per_page, start=1):
        ok = "OK" if len(x_lines) == NUM_COLS + 1 else "LỆCH"
        print(f"  Trang {i}: {len(y_lines)} đường ngang, {len(x_lines)} đường dọc [{ok}]")

    # Xuất overlay cho 3 trang đầu để xem bằng mắt
    n_preview = min(3, len(images))
    print(f"\nXuất overlay {n_preview} trang đầu vào {OUT_DIR}/ để kiểm tra bằng mắt...")
    for i in range(n_preview):
        y_lines, x_lines = all_lines_per_page[i]
        out_path = OUT_DIR / f"page_{i + 1}_overlay.png"
        draw_lines_overlay(images[i], y_lines, x_lines, out_path)
        print(f"  Đã lưu {out_path}")

    print("\nXong. Mở các file overlay để xác nhận đường đỏ/xanh trùng đúng đường kẻ bảng thật.")


if __name__ == "__main__":
    main()
