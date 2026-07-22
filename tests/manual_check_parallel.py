"""Benchmark thật: so sánh xử lý tuần tự vs multiprocessing trên toàn bộ
KVBH.pdf (11 trang) — đo thời gian thật, không suy đoán, vì máy có GPU (mps)
có thể không hưởng lợi từ multiprocessing như giả định gốc (CPU-only).

Chạy: python tests/manual_check_parallel.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pdf_pipeline import (
    convert_pdf_to_images,
    prescan_column_structure,
    compute_page_layout,
    process_pdf_parallel,
)
from core.ocr_engine import OcrEngine
from core.cell_readers import read_page

PDF_PATH = Path(__file__).parent / "KVBH.pdf"


def run_sequential():
    images = convert_pdf_to_images(str(PDF_PATH))
    col_global, all_lines_per_page = prescan_column_structure(images)

    engine = OcrEngine()

    t0 = time.time()
    all_rows = []
    for page_num, img in enumerate(images, start=1):
        y_lines, x_lines = all_lines_per_page[page_num - 1]
        img_h = img.size[1]
        row_boundaries, col_boundaries, _ = compute_page_layout(
            y_lines, x_lines, col_global, img_h, page_num
        )
        rows = read_page(engine, img, row_boundaries, col_boundaries)
        all_rows.extend(rows)
    elapsed = time.time() - t0
    return elapsed, len(all_rows)


def run_parallel(num_workers: int):
    t0 = time.time()
    page_results = process_pdf_parallel(str(PDF_PATH), num_workers=num_workers)
    elapsed = time.time() - t0
    total_rows = sum(len(pr["rows"]) for pr in page_results)
    return elapsed, total_rows


def main():
    print(f"=== Benchmark trên {PDF_PATH.name} (11 trang) ===\n")

    print("[1/2] Chạy TUẦN TỰ (1 tiến trình, model nạp 1 lần)...")
    seq_time, seq_rows = run_sequential()
    print(f"  Xong: {seq_time:.1f}s — {seq_rows} hàng dữ liệu\n")

    for workers in (2, 4):
        print(f"[2/2] Chạy SONG SONG ({workers} tiến trình, mỗi tiến trình tự nạp model riêng)...")
        par_time, par_rows = run_parallel(workers)
        speedup = seq_time / par_time if par_time > 0 else 0
        print(f"  Xong: {par_time:.1f}s — {par_rows} hàng dữ liệu — tăng tốc: {speedup:.2f}x\n")

    print("Lưu ý: nạp model (EasyOCR+VietOCR) mất ~5-15s MỖI tiến trình — với")
    print("số trang ít (11 trang) như test này, overhead nạp model ở mỗi")
    print("worker có thể ăn hết lợi ích song song hoá. Cần nhìn số liệu thật")
    print("thay vì suy đoán.")


if __name__ == "__main__":
    main()
