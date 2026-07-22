"""Tổng hợp confidence per-cell → per-row, xác định ngưỡng cảnh báo.

Không quyết định "đúng/sai" — chỉ tính điểm và gắn nhãn để tầng xuất
(excel_export.py) và tầng web (Giai đoạn 5) hiển thị, người dùng tự xem
lại. Không tự sửa/xoá dữ liệu dựa trên confidence (đúng nguyên tắc "tin cậy
thay vì đoán mù" trong artifact).
"""

from __future__ import annotations

from dataclasses import dataclass

from core.cell_readers import RowCells

# Ngưỡng mặc định — dưới ngưỡng này coi là "cần xem lại". Chọn dựa trên quan
# sát thực tế: các giá trị hallucination rõ ràng (VD "Contermine" trên ô gần
# trống) luôn có confidence quanh 0.26-0.31; các giá trị đọc đúng thường có
# confidence >= 0.4 dù bị nhiễu. Ngưỡng có thể chỉnh theo dữ liệu thật nhiều
# hơn — đây là điểm khởi đầu hợp lý, không phải số tuyệt đối.
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.35


@dataclass
class CellConfidence:
    col: int
    text: str
    confidence: float
    is_low: bool


@dataclass
class RowConfidence:
    row_confidence: float  # confidence thấp nhất trong các ô KHÔNG rỗng của hàng
    low_confidence_cols: list[int]  # chỉ số cột có confidence dưới ngưỡng (chỉ tính ô không rỗng)
    cells: list[CellConfidence]


def score_row(row: RowCells, threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD) -> RowConfidence:
    """Tính confidence cấp hàng từ các CellOcrResult đã có trong RowCells.

    Ô rỗng (text == "") không tính vào row_confidence hay bị gắn cờ low —
    ô trống có thể là hợp lệ (VD Tạm trú thường để trống), không phải lỗi.
    """
    cells: list[CellConfidence] = []
    nonempty_confidences: list[float] = []
    low_cols: list[int] = []

    for col, cell in enumerate(row.cells):
        is_empty = not cell.text.strip()
        is_low = (not is_empty) and cell.confidence < threshold
        cells.append(CellConfidence(col=col, text=cell.text, confidence=cell.confidence, is_low=is_low))
        if not is_empty:
            nonempty_confidences.append(cell.confidence)
        if is_low:
            low_cols.append(col)

    row_conf = min(nonempty_confidences) if nonempty_confidences else 1.0
    return RowConfidence(row_confidence=row_conf, low_confidence_cols=low_cols, cells=cells)


def score_rows(
    rows: list[RowCells], threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD
) -> list[RowConfidence]:
    return [score_row(r, threshold) for r in rows]
