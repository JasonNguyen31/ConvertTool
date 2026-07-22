"""
Điều phối OCR toàn bộ PDF — tuần tự, 1 tiến trình duy nhất, không multiprocessing.

Là điểm nối duy nhất giữa pdf_pipeline.py (cấu trúc trang) và cell_readers.py
(OCR từng cột) cho luồng CLI — pdf_pipeline.py không biết gì về OCR,
cell_readers.py không biết gì về việc lặp qua nhiều trang.
"""

from __future__ import annotations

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


def process_pdf_sequential(
    pdf_path: str,
    poppler_path: str | None = None,
    region: dict | None = None,
    on_page_done: Callable[[dict, int, int], None] | None = None,
    on_column: Callable[[int, str, float], None] | None = None,
) -> list[dict]:
    """
    Pipeline đầy đủ: PDF → ảnh → dò cấu trúc bảng → OCR tuần tự từng trang.

    on_page_done(page_result, page_num, total_pages): gọi ngay sau mỗi trang
    OCR xong — dùng để hiển thị tiến độ và ghi checkpoint theo trang.
    on_column(page_num, label, elapsed_seconds): gọi ngay sau mỗi cột OCR
    xong trong 1 trang — dùng để log tiến độ cấp-cột.

    Trả về list[dict], mỗi phần tử: page_num, rows, row_indices,
    row_boundaries, col_boundaries, avg_confidence, low_confidence_rows.
    """
    engine = OcrEngine()

    images = convert_pdf_to_images(pdf_path, poppler_path)
    col_global, all_lines_per_page = prescan_column_structure(images)
    total_pages = len(images)

    page_results: list[dict] = []

    for page_idx, img in enumerate(images):
        page_num = page_idx + 1
        y_lines, x_lines = all_lines_per_page[page_idx]
        img_h = img.size[1]
        row_boundaries, col_boundaries, col_src = compute_page_layout(
            y_lines, x_lines, col_global, img_h, page_num
        )
        img_np_rgb = np.array(img)

        if col_src.startswith("aligned(subset") or col_src.startswith("local_gap("):
            # Thiếu đường kẻ dọc: compute_page_layout() chỉ đoán được bằng
            # hình học, cần xác thực lại bằng OCR nội dung header
            # (STT / Họ và tên) trước khi tin tưởng col_boundaries.
            candidates = get_col_boundary_candidates(x_lines, col_global)
            if candidates:
                col_boundaries, col_src = choose_column_alignment(
                    engine, img_np_rgb, row_boundaries, candidates
                )

        t_page = time.time()

        def _log_column(label: str) -> None:
            if on_column is not None:
                on_column(page_num, label, time.time() - t_page)

        row_indices = find_data_row_indices(engine, img_np_rgb, row_boundaries, col_boundaries)
        _log_column("lọc hàng dữ liệu (STT+Tên)")
        rows = read_page_given_row_indices(
            engine, img_np_rgb, row_boundaries, col_boundaries, row_indices, region,
            on_column=_log_column,
        )

        row_confidences = score_rows(rows)
        avg_confidence = (
            float(np.mean([rc.row_confidence for rc in row_confidences])) if row_confidences else 1.0
        )
        low_confidence_rows = sum(1 for rc in row_confidences if rc.low_confidence_cols)

        result = {
            "page_num": page_num,
            "rows": rows,
            "row_indices": row_indices,
            "row_boundaries": row_boundaries,
            "col_boundaries": col_boundaries,
            "avg_confidence": avg_confidence,
            "low_confidence_rows": low_confidence_rows,
        }
        page_results.append(result)

        if on_page_done is not None:
            on_page_done(result, page_num, total_pages)

    return page_results
