"""Script kiểm tra tay cho core/ocr_engine.py — chạy thật với vài ô crop từ PDF mẫu.

Chạy: python tests/manual_check_ocr_engine.py
Mục đích: xác nhận OcrEngine khởi tạo được, batch_read_generic (EasyOCR) và
batch_read_vietnamese (VietOCR) chạy đúng và trả về text + confidence hợp lý.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from core.pdf_pipeline import convert_pdf_to_images, prescan_column_structure, compute_page_layout
from core.ocr_engine import OcrEngine

PDF_PATH = Path(__file__).parent / "KVBH.pdf"


def main():
    print("Convert trang 1 sang ảnh...")
    images = convert_pdf_to_images(str(PDF_PATH))
    col_global, all_lines_per_page = prescan_column_structure(images)
    y_lines, x_lines = all_lines_per_page[0]
    img_np = np.array(images[0])  # RGB
    img_h = img_np.shape[0]

    row_boundaries, col_boundaries, col_src = compute_page_layout(
        y_lines, x_lines, col_global, img_h, page_num=1
    )
    print(f"col_src: {col_src}")
    print(f"row_boundaries ({len(row_boundaries)}): {row_boundaries}")

    # Cột STT (index 0) — 5 hàng dữ liệu đầu tiên, dùng row_boundaries đã tính đúng
    x1_stt, x2_stt = col_boundaries[0], col_boundaries[1]
    n_rows = min(5, len(row_boundaries) - 1)
    stt_crops = []
    for i in range(n_rows):
        y1, y2 = row_boundaries[i], row_boundaries[i + 1]
        crop = img_np[y1:y2, x1_stt:x2_stt]
        crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        stt_crops.append(crop_bgr)

    print(f"\nKhởi tạo OcrEngine (nạp EasyOCR + VietOCR, có thể mất chút thời gian)...")
    t0 = time.time()
    engine = OcrEngine()
    print(f"Khởi tạo xong sau {time.time() - t0:.1f}s")

    print(f"\nbatch_read_generic trên {len(stt_crops)} ô cột STT (allowlist số)...")
    t0 = time.time()
    results = engine.batch_read_generic(stt_crops, allowlist="0123456789")
    print(f"Xong sau {time.time() - t0:.2f}s")
    for i, r in enumerate(results):
        print(f"  Hàng {i + 1}: text={r.text!r} confidence={r.confidence:.3f}")

    # Cột Họ và tên (index 1) — thử VietOCR batch
    x1_name, x2_name = col_boundaries[1], col_boundaries[2]
    name_crops_pil = []
    for i in range(n_rows):
        y1, y2 = row_boundaries[i], row_boundaries[i + 1]
        crop = img_np[y1:y2, x1_name:x2_name]
        name_crops_pil.append(Image.fromarray(crop))

    print(f"\nbatch_read_vietnamese trên {len(name_crops_pil)} ô cột Họ và tên (nguyên ô, chưa tách dòng)...")
    t0 = time.time()
    name_results = engine.batch_read_vietnamese(name_crops_pil)
    print(f"Xong sau {time.time() - t0:.2f}s")
    for i, r in enumerate(name_results):
        print(f"  Hàng {i + 1}: text={r.text!r} confidence={r.confidence:.3f}")


if __name__ == "__main__":
    main()
