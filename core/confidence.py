"""Tổng hợp confidence per-cell → per-row, xác định mức cảnh báo.

Không quyết định "đúng/sai" — chỉ tính điểm và gắn nhãn để tầng xuất
(excel_export.py) và tầng web (Giai đoạn 5) hiển thị, người dùng tự xem
lại. Không tự sửa/xoá dữ liệu dựa trên confidence (đúng nguyên tắc "tin cậy
thay vì đoán mù" trong artifact).
"""

from __future__ import annotations

from dataclasses import dataclass

from core.cell_readers import RowCells

# 2 mức cảnh báo: >= YELLOW_THRESHOLD = ổn, [RED_THRESHOLD, YELLOW_THRESHOLD)
# = vàng (nên xem lại), < RED_THRESHOLD = đỏ (rất nên xem lại). Ô rỗng luôn
# ở mức "ok" — rỗng có thể hợp lệ (VD Tạm trú thường để trống), không phải lỗi.
YELLOW_THRESHOLD = 0.9
RED_THRESHOLD = 0.5

_ALERT_OK = "ok"
_ALERT_YELLOW = "yellow"
_ALERT_RED = "red"


@dataclass
class CellConfidence:
    col: int
    text: str
    confidence: float
    alert: str  # "ok" | "yellow" | "red"


@dataclass
class RowConfidence:
    row_confidence: float  # confidence thấp nhất trong các ô KHÔNG rỗng của hàng
    yellow_cols: list[int]
    red_cols: list[int]
    cells: list[CellConfidence]

    @property
    def low_confidence_cols(self) -> list[int]:
        """Gộp yellow+red theo thứ tự cột — dùng khi chỉ cần biết "có cần xem lại không"."""
        return sorted(self.yellow_cols + self.red_cols)


def _alert_for(confidence: float, red_threshold: float, yellow_threshold: float) -> str:
    if confidence < red_threshold:
        return _ALERT_RED
    if confidence < yellow_threshold:
        return _ALERT_YELLOW
    return _ALERT_OK


def score_row(
    row: RowCells,
    red_threshold: float = RED_THRESHOLD,
    yellow_threshold: float = YELLOW_THRESHOLD,
) -> RowConfidence:
    """Tính confidence cấp hàng từ các CellOcrResult đã có trong RowCells."""
    cells: list[CellConfidence] = []
    nonempty_confidences: list[float] = []
    yellow_cols: list[int] = []
    red_cols: list[int] = []

    for col, cell in enumerate(row.cells):
        is_empty = not cell.text.strip()
        alert = _ALERT_OK if is_empty else _alert_for(cell.confidence, red_threshold, yellow_threshold)
        cells.append(CellConfidence(col=col, text=cell.text, confidence=cell.confidence, alert=alert))
        if not is_empty:
            nonempty_confidences.append(cell.confidence)
        if alert == _ALERT_YELLOW:
            yellow_cols.append(col)
        elif alert == _ALERT_RED:
            red_cols.append(col)

    row_conf = min(nonempty_confidences) if nonempty_confidences else 1.0
    return RowConfidence(row_confidence=row_conf, yellow_cols=yellow_cols, red_cols=red_cols, cells=cells)


def score_rows(
    rows: list[RowCells],
    red_threshold: float = RED_THRESHOLD,
    yellow_threshold: float = YELLOW_THRESHOLD,
) -> list[RowConfidence]:
    return [score_row(r, red_threshold, yellow_threshold) for r in rows]
