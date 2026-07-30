"""Ghi Excel từ dữ liệu đã qua result_store.py (list các hàng, mỗi hàng là
list 14 dict cell: text/confidence/alert/...). Tô màu vàng theo mức cảnh báo
confidence (core/confidence.py) — không tự sửa/xoá dữ liệu, chỉ đánh dấu để
người xem tự quyết định (đúng nguyên tắc "tin cậy thay vì đoán mù"), trừ
đúng 1 ngoại lệ: ô Nam/Nữ được core/cell_readers.py tự đoán khi cả 2 cùng
trống cũng dùng màu vàng này để đánh dấu "cần xem lại".

Cấu trúc header 3 dòng + 14 cột port nguyên từ ConvertTool.py gốc (đã kiểm
chứng đúng qua sản xuất thực tế) — không đổi định dạng xuất.
"""

from __future__ import annotations

from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

NUM_COLS = 14

SINGLE_COLS = {
    1: "STT",
    2: "Họ và tên",
    3: "Ngày tháng\nnăm sinh",
    4: "Nam",
    5: "Nữ",
    6: "Số căn cước",
    7: "Dân\ntộc",
    11: "Bầu cử\nĐBQH",
    14: "Ghi chú",
}

GROUP_HEADERS = [
    {"label": "Nơi cư trú", "col_start": 8, "col_end": 10},
    {"label": "Bầu cử đại biểu", "col_start": 12, "col_end": 13},
]

SUB_HEADERS = {
    8: "Thường trú",
    9: "Tạm trú",
    10: "Nơi ở hiện tại",
    12: "Tỉnh,\nthành phố",
    13: "Xã/phường,\nđặc khu",
}

COL_NUMBERS = {
    1: "", 2: "(1)", 3: "(2)", 4: "(3)", 5: "(4)",
    6: "(5)", 7: "(6)", 8: "(7a)", 9: "(7b)", 10: "(7c)",
    11: "(8)", 12: "(9)", 13: "(10)", 14: "(11)",
}

COL_WIDTHS = {
    1: 6, 2: 35, 3: 15, 4: 6, 5: 5,
    6: 16, 7: 10, 8: 25, 9: 25, 10: 25,
    11: 8, 12: 13, 13: 13, 14: 14,
}

_YELLOW_FILL = PatternFill(start_color="FFF3B0", end_color="FFF3B0", fill_type="solid")
_WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
_FILL_BY_ALERT = {"yellow": _YELLOW_FILL}


def renumber_stt(rows: list[list[dict[str, Any]]], start: int = 1) -> None:
    """Đánh lại STT (cột 0) start..start+N-1 cho toàn bộ dữ liệu — KHÔNG dùng
    giá trị OCR của TỪNG hàng (cột STT là cột kém tin cậy nhất, xem README
    gốc: hay đọc sai 7->1715), chỉ tin giá trị OCR của ĐÚNG hàng đầu tiên
    (main.py đọc qua page_results[0]["first_stt_text"]) để biết số bắt đầu —
    nhiều file trong 1 khu vực lớn không bắt đầu từ 1 (VD 615) mà chỉ đánh
    số 1..N máy móc sẽ sai lệch hẳn so với danh sách gốc. Sửa tại chỗ
    (in-place). Reset alert về "ok" vì giá trị hiển thị giờ không còn phụ
    thuộc OCR — tô màu cảnh báo theo confidence cũ sẽ gây hiểu lầm."""
    for i, row in enumerate(rows, start=start):
        row[0] = {**row[0], "text": str(i), "alert": "ok"}


def _create_header(ws: Worksheet) -> None:
    """Vẽ 3 dòng tiêu đề (tên cột, tiêu đề nhóm, số thứ tự cột) theo đúng cấu
    trúc SINGLE_COLS/GROUP_HEADERS/SUB_HEADERS/COL_NUMBERS ở đầu file."""
    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def style_cell(cell, font_size=13, bold=True):
        """Áp font/canh giữa/viền/nền trắng chuẩn cho 1 ô tiêu đề."""
        cell.font = Font(name="Times New Roman", size=font_size, bold=bold)
        cell.alignment = center
        cell.border = border
        cell.fill = _WHITE_FILL

    def set_cell(r1, c1, r2, c2, value, **kwargs):
        """Ghi giá trị vào ô (r1,c1), gộp ô tới (r2,c2) nếu khác, rồi style."""
        cell = ws.cell(row=r1, column=c1, value=value)
        if r1 != r2 or c1 != c2:
            ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)
        style_cell(cell, **kwargs)

    for col_i, label in SINGLE_COLS.items():
        set_cell(1, col_i, 2, col_i, label)
    for grp in GROUP_HEADERS:
        set_cell(1, grp["col_start"], 1, grp["col_end"], grp["label"])
    for col_i, label in SUB_HEADERS.items():
        set_cell(2, col_i, 2, col_i, label)
    for col_i, label in COL_NUMBERS.items():
        set_cell(3, col_i, 3, col_i, label, font_size=11, bold=False)

    ws.row_dimensions[1].height = 38
    ws.row_dimensions[2].height = 38
    ws.row_dimensions[3].height = 18

    for row_cells in ws.iter_rows(min_row=1, max_row=3, min_col=1, max_col=NUM_COLS):
        for cell in row_cells:
            cell.border = border


def export_to_excel(rows: list[list[dict[str, Any]]], excel_path: str, stt_start: int = 1) -> None:
    """Ghi Excel từ list các hàng (mỗi hàng: list 14 dict cell có 'text' và
    'alert'). Đánh lại STT start..start+N-1 trước khi ghi (sửa tại chỗ)."""
    renumber_stt(rows, start=stt_start)

    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Danh sách cử tri"
    ws.sheet_view.zoomScale = 100

    _create_header(ws)

    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    data_font = Font(name="Times New Roman", size=12)
    left_align_cols = {8, 9, 10, 14}  # địa chỉ và ghi chú → căn trái

    for row_data in rows:
        texts = [row_data[i]["text"] if i < len(row_data) else "" for i in range(NUM_COLS)]
        ws.append(texts)

        excel_row = ws[ws.max_row]
        for col_idx, cell in enumerate(excel_row, start=1):
            cell.font = data_font
            cell.border = border
            source_cell = row_data[col_idx - 1] if col_idx - 1 < len(row_data) else {}
            alert = source_cell.get("alert", "")
            cell.fill = _FILL_BY_ALERT.get(alert, _WHITE_FILL)
            if col_idx in left_align_cols:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for col_i, width in COL_WIDTHS.items():
        ws.column_dimensions[get_column_letter(col_i)].width = width

    ws.freeze_panes = "A4"
    wb.save(excel_path)
