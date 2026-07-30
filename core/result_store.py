"""Ghi/đọc kết quả trung gian: text + confidence + bbox mỗi ô, dạng JSON theo
trang. Điểm nối DUY NHẤT giữa pipeline lõi và web review (Giai đoạn 5, chưa
xây) — CLI cũng ghi qua đây để dữ liệu nhất quán dù chạy đường nào.

Không lưu ảnh crop sẵn — chỉ lưu toạ độ (bbox) trong ảnh trang gốc, crop
theo yêu cầu khi cần hiển thị (tránh phình dung lượng, đúng thiết kế trong
artifact phần "Luồng review trực quan").
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.cell_readers import RowCells
from core.confidence import CONFIDENCE_THRESHOLD, score_row


def build_page_result(
    page_num: int,
    rows: list[RowCells],
    row_indices: list[int],
    row_boundaries: list[int],
    col_boundaries: list[int],
    threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Gộp rows (đã OCR + clean) với row_indices/row_boundaries/col_boundaries
    (hình học từ pdf_pipeline.py) thành 1 dict JSON-serializable.

    row_indices phải cùng thứ tự/độ dài với rows (đúng như read_page trả về
    — mỗi RowCells tương ứng 1 phần tử row_indices, dùng để tra lại toạ độ
    hàng thật trong row_boundaries).
    """
    page_rows = []
    for row, row_idx in zip(rows, row_indices):
        y1, y2 = row_boundaries[row_idx], row_boundaries[row_idx + 1]
        row_conf = score_row(row, threshold)
        cells_out = []
        for col, cell in enumerate(row.cells):
            x1, x2 = col_boundaries[col], col_boundaries[col + 1]
            cells_out.append(
                {
                    "col": col,
                    "text": cell.text,
                    "confidence": cell.confidence,
                    "alert": row_conf.cells[col].alert,  # "ok" | "yellow"
                    "manually_corrected": False,  # dành cho Giai đoạn 5 (web sửa tay)
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
            )
        page_rows.append({"row_confidence": row_conf.row_confidence, "cells": cells_out})

    return {"page": page_num, "rows": page_rows}


def save_page_result(job_dir: Path, page_num: int, result: dict[str, Any]) -> Path:
    """Ghi result (từ build_page_result) ra job_dir/page_<NNNN>.json. Trả về đường dẫn đã ghi."""
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / f"page_{page_num:04d}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return path


def load_page_result(path: Path) -> dict[str, Any]:
    """Đọc 1 file page_*.json về dict."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_job_results(job_dir: Path) -> list[dict[str, Any]]:
    """Đọc lại toàn bộ file page_*.json trong job_dir, sắp theo số trang."""
    paths = sorted(job_dir.glob("page_*.json"))
    return [load_page_result(p) for p in paths]


def flatten_rows(job_results: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Gộp toàn bộ hàng từ nhiều trang (đã đọc qua load_job_results) thành 1
    list phẳng các hàng, mỗi hàng là list 14 dict cell — tiện cho excel_export.py
    đọc trực tiếp mà không cần biết cấu trúc JSON theo trang."""
    all_rows = []
    for page in job_results:
        for row in page["rows"]:
            all_rows.append(row["cells"])
    return all_rows
