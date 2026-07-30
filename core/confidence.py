"""Tổng hợp confidence per-cell → per-row, xác định mức cảnh báo.

Không quyết định "đúng/sai" — chỉ tính điểm và gắn nhãn để tầng xuất
(excel_export.py) và tầng web (Giai đoạn 5) hiển thị, người dùng tự xem
lại. Không tự sửa/xoá dữ liệu dựa trên confidence (đúng nguyên tắc "tin cậy
thay vì đoán mù" trong artifact) — trừ đúng 1 ngoại lệ nghiệp vụ ở cột
Nam/Nữ (xem GENDER_COLS bên dưới), do người dùng chủ động yêu cầu.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.cell_readers import RowCells

# 1 mức cảnh báo duy nhất: < CONFIDENCE_THRESHOLD = vàng (nên xem lại), còn
# lại là "ok". Ô rỗng luôn ở mức "ok" — rỗng có thể hợp lệ (VD Tạm trú thường
# để trống), không phải lỗi. (Trước đây có 2 mức vàng/đỏ — bỏ theo yêu cầu:
# quá nhiều ô bị tô màu trong 1 file gây mất niềm tin ở người xem kết quả,
# khiến họ đi kiểm tra lại từng ô dù không cần thiết.)
CONFIDENCE_THRESHOLD = 0.5

_ALERT_OK = "ok"
_ALERT_YELLOW = "yellow"

# Cột Nam/Nữ (0-based, khớp thứ tự cột trong cell_readers.py). Một cử tri
# thật luôn có ĐÚNG 1 trong 2 ô được đánh dấu — nếu core/cell_readers.py phát
# hiện cả 2 cùng trống, nó tự đoán giới tính theo từ đệm trong tên rồi điền X
# (xem _guess_gender_if_missing trong cell_readers.py), luôn kèm confidence
# thấp để RƠI VÀO diện cảnh báo vàng ở đây — không cần logic đặc biệt thêm
# trong module này, chỉ cần _alert_for xử lý bình thường vì ô không còn rỗng.
GENDER_COLS = (3, 4)


@dataclass
class CellConfidence:
    col: int
    text: str
    confidence: float
    alert: str  # "ok" | "yellow"


@dataclass
class RowConfidence:
    row_confidence: float  # confidence thấp nhất trong các ô KHÔNG rỗng của hàng
    yellow_cols: list[int]
    cells: list[CellConfidence]

    @property
    def low_confidence_cols(self) -> list[int]:
        """Alias của yellow_cols — dùng khi chỉ cần biết "có cần xem lại không"."""
        return self.yellow_cols


def _alert_for(confidence: float, threshold: float) -> str:
    """"yellow" nếu confidence dưới ngưỡng, ngược lại "ok"."""
    return _ALERT_YELLOW if confidence < threshold else _ALERT_OK


def score_row(row: RowCells, threshold: float = CONFIDENCE_THRESHOLD) -> RowConfidence:
    """Tính confidence cấp hàng từ các CellOcrResult đã có trong RowCells."""
    cells: list[CellConfidence] = []
    nonempty_confidences: list[float] = []
    yellow_cols: list[int] = []

    for col, cell in enumerate(row.cells):
        is_empty = not cell.text.strip()
        alert = _ALERT_OK if is_empty else _alert_for(cell.confidence, threshold)
        cells.append(CellConfidence(col=col, text=cell.text, confidence=cell.confidence, alert=alert))
        if not is_empty:
            nonempty_confidences.append(cell.confidence)
        if alert == _ALERT_YELLOW:
            yellow_cols.append(col)

    row_conf = min(nonempty_confidences) if nonempty_confidences else 1.0
    return RowConfidence(row_confidence=row_conf, yellow_cols=yellow_cols, cells=cells)


def score_rows(rows: list[RowCells], threshold: float = CONFIDENCE_THRESHOLD) -> list[RowConfidence]:
    """score_row() áp dụng cho cả danh sách hàng."""
    return [score_row(r, threshold) for r in rows]
