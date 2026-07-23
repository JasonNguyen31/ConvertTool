"""
Điều phối OCR toàn bộ PDF.

Mặc định chạy TUẦN TỰ, 1 tiến trình duy nhất (process_pdf_sequential) — an
toàn trên máy CPU-only yếu, ít RAM (xem ghi chú trong main.py). Tuỳ chọn
process_pdf_parallel() chạy nhiều tiến trình song song theo trang (mỗi tiến
trình tự nạp riêng 1 bản OcrEngine) cho máy đủ CPU/RAM — do người dùng chủ
động chọn qua cờ --workers, có kiểm tra cấu hình máy trước (core/system_check.py).

Là điểm nối duy nhất giữa pdf_pipeline.py (cấu trúc trang) và cell_readers.py
(OCR từng cột) cho luồng CLI — pdf_pipeline.py không biết gì về OCR,
cell_readers.py không biết gì về việc lặp qua nhiều trang.
"""

from __future__ import annotations

import multiprocessing
import time
from typing import Callable

import numpy as np

from core.cell_readers import choose_column_alignment, find_data_row_indices, read_page_given_row_indices
from core.confidence import score_rows
from core.ocr_engine import OcrEngine
from core.pdf_pipeline import (
    compute_page_layout,
    convert_pdf_to_images,
    get_col_boundary_candidates,
    prescan_column_structure,
)


def _ocr_one_page(
    engine: OcrEngine,
    page_num: int,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    col_boundaries: list[int],
    col_src: str,
    x_lines: list[int],
    col_global: list[int],
    region: dict | None,
    on_column: Callable[[str], None] | None = None,
) -> dict:
    """
    OCR đầy đủ 1 trang (đã biết row/col boundaries hình học) bằng 1 `engine`
    đã nạp sẵn — dùng chung cho cả process_pdf_sequential() (engine dùng
    chung cho mọi trang) và process_pdf_parallel() (mỗi tiến trình con 1
    engine riêng, gọi hàm này cho từng trang được giao).
    """
    if col_src.startswith("aligned(subset") or col_src.startswith("local_gap("):
        # Thiếu đường kẻ dọc: compute_page_layout() chỉ đoán được bằng hình
        # học, cần xác thực lại bằng OCR nội dung header trước khi tin tưởng
        # col_boundaries.
        candidates = get_col_boundary_candidates(x_lines, col_global)
        if candidates:
            col_boundaries, col_src = choose_column_alignment(engine, img_np_rgb, row_boundaries, candidates)

    row_indices = find_data_row_indices(engine, img_np_rgb, row_boundaries, col_boundaries)
    if on_column is not None:
        on_column("lọc hàng dữ liệu (STT+Tên)")
    rows = read_page_given_row_indices(
        engine, img_np_rgb, row_boundaries, col_boundaries, row_indices, region,
        on_column=on_column,
    )

    row_confidences = score_rows(rows)
    avg_confidence = (
        float(np.mean([rc.row_confidence for rc in row_confidences])) if row_confidences else 1.0
    )
    low_confidence_rows = sum(1 for rc in row_confidences if rc.low_confidence_cols)

    return {
        "page_num": page_num,
        "rows": rows,
        "row_indices": row_indices,
        "row_boundaries": row_boundaries,
        "col_boundaries": col_boundaries,
        "avg_confidence": avg_confidence,
        "low_confidence_rows": low_confidence_rows,
    }


def _prepare_pages(
    pdf_path: str, poppler_path: str | None
) -> tuple[list[np.ndarray], list[int]]:
    """
    Chuẩn bị dữ liệu dùng chung trước khi OCR: convert ảnh + dò cấu trúc cột
    toàn file + layout hình học từng trang (không OCR, rẻ). Trả về
    (danh sách ảnh RGB dạng numpy, ...) — dùng cho cả 2 luồng tuần tự/song song.
    """
    images = convert_pdf_to_images(pdf_path, poppler_path)
    col_global, all_lines_per_page = prescan_column_structure(images)

    pages: list[dict] = []
    for page_idx, img in enumerate(images):
        page_num = page_idx + 1
        y_lines, x_lines = all_lines_per_page[page_idx]
        img_h = img.size[1]
        row_boundaries, col_boundaries, col_src = compute_page_layout(
            y_lines, x_lines, col_global, img_h, page_num
        )
        pages.append(
            {
                "page_num": page_num,
                "img_np_rgb": np.array(img),
                "row_boundaries": row_boundaries,
                "col_boundaries": col_boundaries,
                "col_src": col_src,
                "x_lines": x_lines,
                "col_global": col_global,
            }
        )
    return pages, col_global


def process_pdf_sequential(
    pdf_path: str,
    poppler_path: str | None = None,
    region: dict | None = None,
    on_page_done: Callable[[dict, int, int], None] | None = None,
    on_column: Callable[[int, str, float], None] | None = None,
) -> list[dict]:
    """
    Pipeline đầy đủ: PDF → ảnh → dò cấu trúc bảng → OCR tuần tự từng trang, 1
    tiến trình duy nhất — dùng lại đúng 1 OcrEngine cho mọi trang (không nạp
    lại model mỗi trang).

    on_page_done(page_result, page_num, total_pages): gọi ngay sau mỗi trang
    OCR xong — dùng để hiển thị tiến độ và ghi checkpoint theo trang.
    on_column(page_num, label, elapsed_seconds): gọi ngay sau mỗi cột OCR
    xong trong 1 trang — dùng để log tiến độ cấp-cột.

    Trả về list[dict], mỗi phần tử: page_num, rows, row_indices,
    row_boundaries, col_boundaries, avg_confidence, low_confidence_rows.
    """
    engine = OcrEngine()
    pages, _col_global = _prepare_pages(pdf_path, poppler_path)
    total_pages = len(pages)

    page_results: list[dict] = []
    for page in pages:
        page_num = page["page_num"]
        t_page = time.time()

        def _log_column(label: str, _page_num: int = page_num) -> None:
            if on_column is not None:
                on_column(_page_num, label, time.time() - t_page)

        result = _ocr_one_page(
            engine,
            page_num,
            page["img_np_rgb"],
            page["row_boundaries"],
            page["col_boundaries"],
            page["col_src"],
            page["x_lines"],
            page["col_global"],
            region,
            on_column=_log_column,
        )
        page_results.append(result)

        if on_page_done is not None:
            on_page_done(result, page_num, total_pages)

    return page_results


# ---------------------------------------------------------------------------
# Chạy song song nhiều tiến trình (tuỳ chọn, do người dùng chủ động bật qua
# --workers) — mỗi tiến trình con tự nạp riêng 1 OcrEngine. Xem
# core/system_check.py để biết cách chọn số tiến trình an toàn theo cấu hình
# máy trước khi gọi hàm này.
# ---------------------------------------------------------------------------

_worker_engine: OcrEngine | None = None
_worker_region: dict | None = None


def _init_worker(region: dict | None) -> None:
    global _worker_engine, _worker_region
    _worker_engine = OcrEngine()
    _worker_region = region


def _worker_process_page(task: dict) -> dict:
    global _worker_engine, _worker_region
    assert _worker_engine is not None
    return _ocr_one_page(
        _worker_engine,
        task["page_num"],
        task["img_np_rgb"],
        task["row_boundaries"],
        task["col_boundaries"],
        task["col_src"],
        task["x_lines"],
        task["col_global"],
        _worker_region,
        on_column=None,  # không có cách báo tiến độ cấp-cột xuyên tiến trình gọn gàng — chỉ báo cấp-trang
    )


def process_pdf_parallel(
    pdf_path: str,
    workers: int,
    poppler_path: str | None = None,
    region: dict | None = None,
    on_page_done: Callable[[dict, int, int], None] | None = None,
) -> list[dict]:
    """
    Như process_pdf_sequential(), nhưng OCR nhiều trang CÙNG LÚC bằng
    `workers` tiến trình (multiprocessing.Pool) — mỗi tiến trình tự nạp riêng
    1 OcrEngine (~1-2GB RAM/tiến trình). Không có tiến độ cấp-cột (on_column)
    trong chế độ này — chỉ báo được khi 1 trang xong hoàn toàn, vì các cột
    được OCR bên trong tiến trình con.

    Trả về list[dict] ĐÃ SẮP THEO SỐ TRANG (dù các trang có thể hoàn thành
    không theo thứ tự do chạy song song).
    """
    pages, _col_global = _prepare_pages(pdf_path, poppler_path)
    total_pages = len(pages)

    page_results: list[dict] = []
    with multiprocessing.Pool(processes=workers, initializer=_init_worker, initargs=(region,)) as pool:
        for result in pool.imap_unordered(_worker_process_page, pages, chunksize=1):
            page_results.append(result)
            if on_page_done is not None:
                on_page_done(result, result["page_num"], total_pages)

    page_results.sort(key=lambda r: r["page_num"])
    return page_results
