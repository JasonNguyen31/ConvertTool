"""
    Script kiểm tra tay riêng cho bug vừa fix: ocr_pipeline.py trước đây chỉ
    kích hoạt choose_column_alignment() (OCR-xác thực nội dung khi thiếu
    đường kẻ dọc) cho nhãn "aligned(subset...)", bỏ sót nhãn "local_gap(...)"
    — trường hợp thiếu ĐÚNG 1 đường, phổ biến hơn nhiều trong thực tế
    (18/50 trang trên Khuvuc16.pdf so với 6/50 trang case affine).

    Chạy TOÀN BỘ số trang của PDF nhưng KHÔNG OCR hết 14 cột như
    process_pdf_sequential() thật — chỉ chạy đúng đoạn logic dò cấu trúc +
    xác thực (choose_column_alignment chỉ OCR 5 hàng đầu, rẻ), nên nhanh hơn
    nhiều so với chạy full main.py trên PDF nhiều trang.

    Chạy: python tests/manual_check_col_alignment_fix.py [đường-dẫn-pdf]
    Mặc định dùng ../Khuvuc16.pdf (file thực tế đã phát hiện bug này).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.cell_readers import choose_column_alignment
from core.ocr_engine import OcrEngine
from core.pdf_pipeline import (
    compute_page_layout,
    convert_pdf_to_images,
    get_col_boundary_candidates,
    prescan_column_structure,
)

DEFAULT_PDF = Path(__file__).resolve().parent.parent / "Khuvuc16.pdf"


def main():
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    if not pdf_path.exists():
        print(f"Không tìm thấy {pdf_path}")
        print(f"Cách dùng: python {Path(__file__).name} [đường-dẫn-pdf]")
        return

    print(f"Đang convert {pdf_path.name} sang ảnh (DPI 300)...")
    images = convert_pdf_to_images(str(pdf_path))
    print(f"Tổng số trang: {len(images)}")

    print("\nĐang dò đường kẻ + tính col_global (median)...")
    col_global, all_lines_per_page = prescan_column_structure(images)

    print("\nNạp OcrEngine (EasyOCR + VietOCR) — cần cho bước OCR-xác thực...")
    engine = OcrEngine()

    print("\n--- Kiểm tra trang nào kích hoạt OCR-xác thực, và kết quả chọn giả thuyết ---")
    triggered_pages = []
    problems = []

    for page_idx, img in enumerate(images):
        page_num = page_idx + 1
        y_lines, x_lines = all_lines_per_page[page_idx]
        img_h = img.size[1]
        row_boundaries, col_boundaries, col_src = compute_page_layout(
            y_lines, x_lines, col_global, img_h, page_num
        )

        if not (col_src.startswith("aligned(subset") or col_src.startswith("local_gap(")):
            continue

        img_np_rgb = np.array(img)
        candidates = get_col_boundary_candidates(x_lines, col_global)
        if not candidates:
            problems.append(f"Trang {page_num}: col_src={col_src!r} nhưng candidates rỗng — bất thường")
            continue

        final_boundaries, final_label = choose_column_alignment(
            engine, img_np_rgb, row_boundaries, candidates
        )

        verified = "xacthuc_noidung" in final_label
        status = "DA_XAC_THUC" if verified else "KHONG_xac_thuc_duoc (dung fallback)"
        print(f"  Trang {page_num}: nhan_goc={col_src!r} -> chon={final_label!r} [{status}]")
        triggered_pages.append(page_num)

        if not verified:
            problems.append(
                f"Trang {page_num}: KHÔNG xác thực được bằng nội dung (nhãn cuối: {final_label}) "
                f"— cần xem thủ công bằng mắt, có thể trang không có header trong phạm vi probe."
            )

    print(f"\nTổng số trang kích hoạt bước xác thực: {len(triggered_pages)}/{len(images)}")
    print("(Trước khi fix, các trang có nhãn gốc bắt đầu bằng 'local_gap(' sẽ KHÔNG xuất hiện ở trên —"
          " đây chính là bug đã sửa: kiểm tra xem có đúng TẤT CẢ trang bị lệch đều được liệt kê không.)")

    print("\n=== KẾT QUẢ ===")
    if problems:
        print(f"CÓ {len(problems)} VẤN ĐỀ CẦN XEM LẠI:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    else:
        print("KHÔNG PHÁT HIỆN VẤN ĐỀ. Mọi trang thiếu/thừa đường kẻ đều được xác thực bằng nội dung thành công.")


if __name__ == "__main__":
    main()
