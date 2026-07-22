"""
    Script kiểm tra tay (không phải unit test tự động) cho core/pdf_pipeline.py.
    Chạy: python tests/manual_check_pdf_pipeline.py [đường-dẫn-pdf]
    Mặc định dùng ../Khuvuc16.pdf (đổi bằng cách truyền đường dẫn khác).

    Mục đích:
    1. Xác nhận DPI 300 vẫn dò đủ 15 đường dọc / số đường ngang hợp lý.
    2. Xuất ảnh có vẽ đè đường kẻ detect được để xem trực quan.
    3. Kiểm tra compute_page_layout() trên TOÀN BỘ số trang của PDF — đặc biệt
       bug đã tìm và vá: hàng "mở" cuối trang (row_boundaries.append(img_height))
       từng bị thêm cả khi bảng đã đóng khung đầy đủ, biến whitespace/footer
       thành 1 "hàng dữ liệu" cao bất thường (gấp 3-4 lần hàng thật), làm phình
       batch OCR checkbox tới mức tràn RAM (xem lịch sử debug session).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core.pdf_pipeline import (
    NUM_COLS,
    compute_page_layout,
    convert_pdf_to_images,
    prescan_column_structure,
)

DEFAULT_PDF = Path(__file__).resolve().parent.parent / "Khuvuc16.pdf"
OUT_DIR = Path(__file__).parent / "_manual_check_output"

# Ngưỡng để phát hiện "hàng cuối bất thường" tái diễn — PHẢI khớp
# _MAX_TRAILING_ROW_RATIO trong core/pdf_pipeline.py, nới thêm 0.5 để tránh
# báo động giả ở ranh giới đúng bằng ngưỡng.
_TRAILING_ROW_ALERT_RATIO = 2.5


def draw_lines_overlay(img_pil, y_lines, x_lines, out_path) -> bool:
    """Trả về True nếu ghi file thành công.

    KHÔNG dùng cv2.imwrite() trực tiếp — đã xác nhận thực tế: cv2.imwrite()
    trên Windows ÂM THẦM TRẢ VỀ False (không ghi được gì, không raise lỗi)
    khi đường dẫn TUYỆT ĐỐI chứa ký tự có dấu tiếng Việt (project nằm trong
    thư mục "Thực Tập"). Dùng cv2.imencode() + numpy.tofile() — tofile() dùng
    API mở file của Python (xử lý Unicode đúng), không qua fopen() nội bộ lỗi
    của OpenCV.
    """
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    for y in y_lines:
        cv2.line(img_bgr, (0, y), (img_bgr.shape[1], y), (0, 0, 255), 2)
    for x in x_lines:
        cv2.line(img_bgr, (x, 0), (x, img_bgr.shape[0]), (255, 0, 0), 2)
    ok, encoded = cv2.imencode(".png", img_bgr)
    if not ok:
        return False
    encoded.tofile(str(out_path))
    return True


def main():
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    if not pdf_path.exists():
        print(f"Không tìm thấy {pdf_path}")
        print(f"Cách dùng: python {Path(__file__).name} [đường-dẫn-pdf]")
        return

    OUT_DIR.mkdir(exist_ok=True)

    print(f"Đang convert {pdf_path.name} sang ảnh (DPI 300)...")
    images = convert_pdf_to_images(str(pdf_path))
    print(f"Tổng số trang: {len(images)}")

    print("\nĐang dò đường kẻ + tính col_global (median)...")
    col_global, all_lines_per_page = prescan_column_structure(images)
    print(f"col_global ({len(col_global)} đường, kỳ vọng {NUM_COLS + 1}): {col_global}")
    assert len(col_global) == NUM_COLS + 1, "col_global sai số lượng mốc cột!"

    print("\n--- Kiểm tra compute_page_layout() trên TOÀN BỘ trang ---")
    problems: list[str] = []
    row_counts: list[int] = []
    col_src_counter: dict[str, int] = {}
    zero_height_rows = 0

    for page_idx, (img, (y_lines, x_lines)) in enumerate(zip(images, all_lines_per_page)):
        page_num = page_idx + 1
        img_h = img.size[1]
        row_boundaries, col_boundaries, col_src = compute_page_layout(
            y_lines, x_lines, col_global, img_h, page_num
        )

        col_src_key = col_src.split("(")[0].strip()
        col_src_counter[col_src_key] = col_src_counter.get(col_src_key, 0) + 1

        if len(col_boundaries) != NUM_COLS + 1:
            problems.append(f"Trang {page_num}: col_boundaries có {len(col_boundaries)} mốc (kỳ vọng {NUM_COLS + 1})")

        num_rows = len(row_boundaries) - 1
        row_counts.append(num_rows)
        heights = [row_boundaries[i + 1] - row_boundaries[i] for i in range(num_rows)]

        for i, h in enumerate(heights):
            if h <= 0:
                zero_height_rows += 1
                problems.append(f"Trang {page_num} hàng {i}: chiều cao {h}px (<=0!)")

        if num_rows >= 3:
            median_h = float(np.median(heights))
            last_h = heights[-1]
            if median_h > 0 and last_h > _TRAILING_ROW_ALERT_RATIO * median_h:
                problems.append(
                    f"Trang {page_num}: hàng cuối cao {last_h}px so median {median_h:.0f}px "
                    f"(tỷ lệ {last_h / median_h:.1f}x) — NGHI NGỜ BUG HÀNG THỪA TÁI DIỄN"
                )

    print(f"Phân bố nguồn col_boundaries trên {len(images)} trang:")
    for k, v in sorted(col_src_counter.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v} trang")

    print(f"\nSố hàng/trang: min={min(row_counts)}, max={max(row_counts)}, "
          f"trung bình={sum(row_counts) / len(row_counts):.1f}")
    print(f"Hàng có chiều cao <=0: {zero_height_rows}")

    # Xuất overlay cho 3 trang đầu để xem bằng mắt
    n_preview = min(3, len(images))
    print(f"\nXuất overlay {n_preview} trang đầu vào {OUT_DIR}/ để kiểm tra bằng mắt...")
    for i in range(n_preview):
        y_lines, x_lines = all_lines_per_page[i]
        out_path = OUT_DIR / f"page_{i + 1}_overlay.png"
        ok = draw_lines_overlay(images[i], y_lines, x_lines, out_path)
        if ok and out_path.exists():
            print(f"  Đã lưu {out_path}")
        else:
            problems.append(f"KHÔNG ghi được ảnh overlay {out_path} (cv2.imencode/tofile thất bại)")
            print(f"  LỖI: không ghi được {out_path}")

    print("\n=== KẾT QUẢ ===")
    if problems:
        print(f"CÓ {len(problems)} VẤN ĐỀ:")
        for p in problems[:30]:
            print(f"  - {p}")
        if len(problems) > 30:
            print(f"  ... và {len(problems) - 30} vấn đề khác")
        sys.exit(1)
    else:
        print("KHÔNG PHÁT HIỆN VẤN ĐỀ. Giai đoạn 1 (pdf_pipeline.py) ỔN.")
        print("Mở các file overlay để xác nhận thêm bằng mắt (đường đỏ/xanh trùng đúng đường kẻ bảng thật).")


if __name__ == "__main__":
    main()
