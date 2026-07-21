"""
    PDF → ảnh và phát hiện cấu trúc bảng (đường kẻ ngang/dọc).
    Module này KHÔNG chứa OCR; chỉ trả về toạ độ pixel để cell_readers.py dùng khi crop từng ô.
"""

from __future__ import annotations

import numpy as np
import cv2
import pdf2image
from PIL import Image

DPI = 300
NUM_COLS = 14
_DPI_SCALE = DPI / 300 


def convert_pdf_to_images(pdf_path: str, poppler_path: str | None = None) -> list[Image.Image]:
    """
        Chuyển toàn bộ trang PDF thành list ảnh RGB ở DPI đã cấu hình.
        poppler_path: thư mục chứa binary poppler (vendor/poppler/win trên Windows).
        None trên macOS/Linux nếu poppler đã có sẵn trong PATH (qua Homebrew/apt).
    """
    if poppler_path is not None:
        return pdf2image.convert_from_path(pdf_path, dpi=DPI, poppler_path=poppler_path)
    return pdf2image.convert_from_path(pdf_path, dpi=DPI)


def preprocess_for_line_detection(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    return thresh


def detect_line_boundaries(img_bgr: np.ndarray) -> tuple[list[int], list[int]]:
    """
        Trả về (y_lines, x_lines): toạ độ các đường kẻ ngang và dọc của bảng.
        y_lines phân tách các hàng, x_lines phân tách các cột 
        (NUM_COLS cột hoàn chỉnh cho ra NUM_COLS + 1 đường dọc).
    """
    thresh = preprocess_for_line_detection(img_bgr)
    h, w = thresh.shape

    # Đường ngang: morphology open theo chiều ngang, sum theo hàng
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 25, 1))
    hl = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, hk, iterations=2)
    rsum = np.sum(hl, axis=1)

    y_lines: list[int] = []
    in_line = False
    sy = 0
    for y in range(h):
        if rsum[y] > w * 0.25 and not in_line:
            in_line = True
            sy = y
        elif rsum[y] <= w * 0.25 and in_line:
            in_line = False
            y_lines.append((sy + y) // 2)

    min_gap_y = int(30 * _DPI_SCALE)
    merged: list[int] = []
    for y in y_lines:
        if merged and y - merged[-1] < min_gap_y:
            merged[-1] = (merged[-1] + y) // 2
        else:
            merged.append(y)
    y_lines = merged

    # Đường dọc: morphology open theo chiều dọc, sum theo cột
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 20))
    vl = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vk, iterations=2)
    csum = np.sum(vl, axis=0)

    x_lines: list[int] = []
    in_line = False
    sx = 0
    for x in range(w):
        if csum[x] > h * 0.10 and not in_line:
            in_line = True
            sx = x
        elif csum[x] <= h * 0.10 and in_line:
            in_line = False
            mid = (sx + x) // 2
            if not x_lines or mid - x_lines[-1] > 20:
                x_lines.append(mid)

    return y_lines, x_lines


def find_range_index(value: int, boundaries: list[int]) -> int:
    """ Tìm chỉ số khoảng [boundaries[i], boundaries[i+1]) chứa value. -1 nếu ngoài. """
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= value < boundaries[i + 1]:
            return i
    return -1


def align_col_boundaries(x_lines_page: list[int], col_global: list[int]) -> tuple[list[int], str]:
    """
        Căn chỉnh col_global vào vị trí thực trên trang hiện tại.
        Ưu tiên: dùng thẳng x_lines_page nếu đủ số cột và gần col_global (per-page)
        → scale tuyến tính nếu tỉ lệ span lệch <15% → chỉ shift offset.
        Trả về (toạ độ đã align, nhãn nguồn để log/debug).
    """
    g_left, g_right = col_global[0], col_global[-1]

    if len(x_lines_page) < 2:
        return col_global, "global(no-lines)"

    p_left, p_right = x_lines_page[0], x_lines_page[-1]
    g_span = g_right - g_left
    p_span = p_right - p_left

    if g_span > 0 and p_span > 0 and abs(p_span / g_span - 1) < 0.15:
        scale = p_span / g_span
        offset = p_left - g_left * scale
        aligned = [int(x * scale + offset) for x in col_global]
    else:
        offset = p_left - g_left
        aligned = [x + offset for x in col_global]

    if len(x_lines_page) == NUM_COLS + 1:
        max_dev = max(abs(x_lines_page[i] - aligned[i]) for i in range(NUM_COLS + 1))
        if max_dev < int(50 * _DPI_SCALE):
            return x_lines_page, "per-page"
        return aligned, f"aligned(dev={max_dev}px)"

    return aligned, f"aligned(n={len(x_lines_page)})"


def prescan_column_structure(images: list[Image.Image]) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    """
        Dò đường kẻ trên toàn bộ trang trước khi OCR, tính col_global làm median.
        Trả về (col_global, all_lines_per_page) — all_lines_per_page giữ lại
        (y_lines, x_lines) mỗi trang để dùng lại khi align, tránh detect 2 lần.
    """
    all_lines_per_page: list[tuple[list[int], list[int]]] = []
    valid_x_lines: list[list[int]] = []

    for img_pil in images:
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        y_lines, x_lines = detect_line_boundaries(img_bgr)
        all_lines_per_page.append((y_lines, x_lines))
        if len(x_lines) == NUM_COLS + 1:
            valid_x_lines.append(x_lines)

    if valid_x_lines:
        col_global = [
            int(np.median([xl[i] for xl in valid_x_lines]))
            for i in range(NUM_COLS + 1)
        ]
    else:
        col_global = all_lines_per_page[0][1]

    return col_global, all_lines_per_page


def compute_page_layout(
    y_lines_page: list[int],
    x_lines_page: list[int],
    col_global: list[int],
    img_height: int,
    page_num: int,
    pad: int | None = None,
) -> tuple[list[int], list[int], str]:
    """
        Tính row_boundaries và col_boundaries thực tế cho một trang.
        page_num bắt đầu từ 1; trang đầu bỏ 3 hàng header như bản gốc.
    """
    if pad is None:
        pad = int(8 * _DPI_SCALE)

    col_boundaries, col_src = align_col_boundaries(x_lines_page, col_global)

    data_start = 3 if page_num == 1 else 0
    row_boundaries = [y_lines_page[i] - pad for i in range(data_start, len(y_lines_page))]
    row_boundaries.append(img_height)

    return row_boundaries, col_boundaries, col_src
