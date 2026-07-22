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

# Giới hạn số trang tối đa xử lý 1 lần chạy — máy CPU-only chạy tuần tự, 1
# trang có thể mất vài phút; không giới hạn thì PDF quá dài (vài trăm trang)
# sẽ chạy hàng giờ không dự đoán được. PDF dài hơn vẫn chạy được, chỉ xử lý
# đúng MAX_PAGES trang đầu rồi dừng (không báo lỗi) — xem convert_pdf_to_images().
MAX_PAGES = 50


def _detect_skew_angle(img_bgr: np.ndarray) -> float:
    """
    Đo góc lệch (độ) của trang scan, dựa trên các đường kẻ ngang của bảng
    bằng Hough Transform. Trả về góc trung vị của các đường gần ngang tìm được,
    hoặc 0.0 nếu không đủ đường để ước lượng đáng tin (< 5 đường).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    w = thresh.shape[1]

    lines = cv2.HoughLinesP(
        thresh, 1, np.pi / 180, threshold=200,
        minLineLength=w // 3, maxLineGap=20,
    )
    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 10:  # chỉ lấy đường gần ngang, loại đường dọc lẫn vào
            angles.append(angle)

    if len(angles) < 5:
        return 0.0
    return float(np.median(angles))


def _deskew_image(img_pil: Image.Image, max_angle: float = 8.0) -> Image.Image:
    """
    Xoay ảnh để chỉnh thẳng khi trang scan bị lệch, dựa trên góc đo được từ
    _detect_skew_angle(). Không xoay nếu góc quá nhỏ (không đáng kể) hoặc quá
    lớn (vượt max_angle — khả năng đo sai hơn là lệch thật).
    """
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    angle = _detect_skew_angle(img_bgr)
    if abs(angle) < 0.05 or abs(angle) > max_angle:
        return img_pil

    h, w = img_bgr.shape[:2]
    center = (w / 2, h / 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_bgr = cv2.warpAffine(
        img_bgr, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(cv2.cvtColor(rotated_bgr, cv2.COLOR_BGR2RGB))


def get_total_page_count(pdf_path: str, poppler_path: str | None = None) -> int:
    """
    Đếm tổng số trang PDF bằng poppler pdfinfo — KHÔNG render ảnh, rẻ hơn
    nhiều so với convert_from_path() toàn bộ file. Dùng để biết PDF có vượt
    MAX_PAGES hay không (main.py cần con số này để cảnh báo người dùng biết
    bao nhiêu trang bị bỏ qua — convert_pdf_to_images() tự cắt bớt nhưng
    không tự báo cho người dùng).
    """
    kwargs = {"poppler_path": poppler_path} if poppler_path is not None else {}
    info = pdf2image.pdfinfo_from_path(pdf_path, **kwargs)
    return int(info["Pages"])


def convert_pdf_to_images(pdf_path: str, poppler_path: str | None = None) -> list[Image.Image]:
    """
    Chuyển tối đa MAX_PAGES trang đầu của PDF thành list ảnh RGB ở DPI đã cấu
    hình, tự động chỉnh thẳng (deskew) từng trang. PDF dài hơn MAX_PAGES
    không báo lỗi — chỉ convert đúng MAX_PAGES trang đầu (không tốn công
    render các trang không dùng tới). poppler_path: thư mục chứa binary
    poppler (cần trên Windows; None nếu poppler đã có sẵn trong PATH).
    """
    kwargs: dict = {"dpi": DPI, "last_page": MAX_PAGES}
    if poppler_path is not None:
        kwargs["poppler_path"] = poppler_path
    images = pdf2image.convert_from_path(pdf_path, **kwargs)
    return [_deskew_image(img) for img in images]


def preprocess_for_line_detection(img_bgr: np.ndarray) -> np.ndarray:
    """
    Nhị phân hoá ảnh (threshold ngược) để chuẩn bị cho bước dò đường kẻ bảng.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    return thresh


def detect_line_boundaries(img_bgr: np.ndarray, edge_pad: int = 20) -> tuple[list[int], list[int]]:
    """
    Dò đường kẻ ngang/dọc của bảng bằng OpenCV morphology, trả về toạ độ pixel
    (y_lines, x_lines): y_lines phân tách các hàng, x_lines phân tách các cột
    (NUM_COLS cột hoàn chỉnh cho ra NUM_COLS + 1 đường dọc).

    edge_pad: đệm thêm viền trắng quanh ảnh trước khi dò, để không bỏ sót
    đường kẻ nằm sát mép ảnh (morphology cần khoảng trắng ở cả hai bên mới
    cô lập được đường kẻ thành 1 đoạn liên tục).
    """
    padded_bgr = cv2.copyMakeBorder(
        img_bgr, edge_pad, edge_pad, edge_pad, edge_pad,
        cv2.BORDER_CONSTANT, value=(255, 255, 255),
    )
    thresh = preprocess_for_line_detection(padded_bgr)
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

    # Trừ lại phần đệm để toạ độ khớp với ảnh GỐC (chưa đệm viền) — mọi nơi
    # khác trong pipeline (crop OCR, overlay...) đều làm việc trên ảnh gốc.
    y_lines = [y - edge_pad for y in y_lines]
    x_lines = [x - edge_pad for x in x_lines]

    return y_lines, x_lines


def find_range_index(value: int, boundaries: list[int]) -> int:
    """
    Tìm chỉ số khoảng [boundaries[i], boundaries[i+1]) chứa value.
    Trả về -1 nếu value nằm ngoài mọi khoảng.
    """
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= value < boundaries[i + 1]:
            return i
    return -1


def _fit_affine(x_pts: list[int], g_pts: list[int]) -> tuple[float, float, float]:
    """
    Khớp affine x ≈ scale*g + offset bằng bình phương tối thiểu.
    Trả về (scale, offset, residual) — residual càng nhỏ càng khớp tốt.
    """
    g = np.array(g_pts, dtype=float)
    x = np.array(x_pts, dtype=float)
    if len(g) < 2 or np.ptp(g) == 0:
        return 1.0, (x_pts[0] - g_pts[0] if g_pts else 0.0), float("inf")
    scale, offset = np.polyfit(g, x, 1)
    residual = float(np.sum((scale * g + offset - x) ** 2))
    return float(scale), float(offset), residual


def _local_gap_candidates(x_lines_page: list[int], n_expected: int) -> list[tuple[list[int], str]]:
    """
    Khi thiếu ĐÚNG 1 đường dọc: ngoại suy điểm thiếu bằng khoảng cách trung vị
    giữa các đường đã dò được trên chính trang này (không dùng dữ liệu từ
    trang khác). Trả về 2 giả thuyết: thêm điểm trước đường trái nhất (thiếu
    đường đầu bảng), hoặc thêm điểm sau đường phải nhất (thiếu đường cuối bảng).
    """
    k = len(x_lines_page)
    if k != n_expected - 1 or k < 2:
        return []

    gaps = [x_lines_page[i + 1] - x_lines_page[i] for i in range(k - 1)]
    median_gap = int(np.median(gaps))
    if median_gap <= 0:
        return []

    prepend = [x_lines_page[0] - median_gap] + list(x_lines_page)
    append = list(x_lines_page) + [x_lines_page[-1] + median_gap]
    return [
        (prepend, f"local_gap(n={k},them_truoc,gap={median_gap})"),
        (append, f"local_gap(n={k},them_sau,gap={median_gap})"),
    ]


def get_col_boundary_candidates(
    x_lines_page: list[int], col_global: list[int]
) -> list[tuple[list[int], str]]:
    """
    Khi x_lines_page thiếu đường so với col_global: trả về TẤT CẢ giả thuyết
    hợp lý về vị trí đường bị thiếu (đầu/giữa/cuối), sắp theo độ ưu tiên —
    KHÔNG tự chọn giả thuyết nào đúng. Ưu tiên _local_gap_candidates() (ngoại
    suy bằng khoảng cách thật của chính trang) khi thiếu đúng 1 đường, sau đó
    mới tới các giả thuyết khớp đoạn con với col_global (affine-fit toàn cục).
    Việc xác thực giả thuyết nào đúng bằng nội dung OCR thuộc về
    core/cell_readers.py. Trả về [] nếu không có gì để đoán.
    """
    n = len(col_global)
    k = len(x_lines_page)
    if k >= n or k < 2:
        return []

    local_candidates = _local_gap_candidates(x_lines_page, n)

    scored: list[tuple[list[int], str, float]] = []
    for start in range(0, n - k + 1):
        subset = col_global[start:start + k]
        scale, offset, residual = _fit_affine(x_lines_page, subset)
        aligned = [int(g * scale + offset) for g in col_global]
        label = f"aligned(subset,n={k},thieu_truoc_diem={start})"
        scored.append((aligned, label, residual))

    scored.sort(key=lambda c: c[2])
    affine_candidates = [(aligned, label) for aligned, label, _ in scored]

    return local_candidates + affine_candidates


def align_col_boundaries(x_lines_page: list[int], col_global: list[int]) -> tuple[list[int], str]:
    """
    Căn chỉnh col_global vào vị trí thực trên trang hiện tại. Ưu tiên dùng
    thẳng x_lines_page nếu đủ số cột và gần col_global; scale/dịch nếu lệch
    nhẹ nhưng đều; dùng giả thuyết khớp hình học tốt nhất (chưa xác thực nội
    dung) nếu thiếu đường. Trả về (toạ độ đã căn chỉnh, nhãn nguồn để log/debug).
    """
    g_left, g_right = col_global[0], col_global[-1]
    n_expected = len(col_global)

    if len(x_lines_page) < 2:
        return col_global, "global(no-lines)"

    if len(x_lines_page) < n_expected:
        # Module này không chứa OCR — nơi có OcrEngine (ocr_pipeline.py) nên
        # gọi get_col_boundary_candidates() trực tiếp để xác thực lại bằng
        # nội dung thay vì tin tưởng tuyệt đối kết quả này.
        candidates = get_col_boundary_candidates(x_lines_page, col_global)
        return candidates[0]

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

    if len(x_lines_page) == n_expected:
        max_dev = max(abs(x_lines_page[i] - aligned[i]) for i in range(n_expected))
        if max_dev < int(50 * _DPI_SCALE):
            return x_lines_page, "per-page"
        return aligned, f"aligned(dev={max_dev}px)"

    return aligned, f"aligned(n={len(x_lines_page)})"


def prescan_column_structure(images: list[Image.Image]) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    """
    Dò đường kẻ dọc trên toàn bộ trang PDF, lấy vị trí trung vị (median) làm
    chuẩn chung cho cả file (col_global) — dùng để đối chiếu khi 1 trang scan
    lệch. Trả về (col_global, all_lines_per_page); all_lines_per_page giữ lại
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


_MAX_TRAILING_ROW_RATIO = 2.0  # xem ghi chú trong _should_append_trailing_row


def _should_append_trailing_row(used_lines: list[int], img_height: int) -> bool:
    """
    Quyết định có nên thêm 1 "hàng mở" từ đường kẻ ngang cuối cùng tới đáy ảnh
    hay không — dùng khi hàng dữ liệu cuối bị cắt ngang trang, chưa có đường
    kẻ đóng khung phía dưới. Không thêm nếu khoảng trống còn lại chỉ là
    whitespace/footer (cao bất thường so với hàng bảng trung vị).
    """
    if len(used_lines) < 2:
        return True  # không đủ dữ liệu để ước tính median — giữ hành vi cũ

    gaps = [used_lines[i + 1] - used_lines[i] for i in range(len(used_lines) - 1)]
    median_gap = float(np.median(gaps))
    if median_gap <= 0:
        return True

    trailing_gap = img_height - used_lines[-1]
    return trailing_gap <= _MAX_TRAILING_ROW_RATIO * median_gap


def compute_page_layout(
    y_lines_page: list[int],
    x_lines_page: list[int],
    col_global: list[int],
    img_height: int,
    page_num: int,
    pad: int | None = None,
) -> tuple[list[int], list[int], str]:
    """
    Tính row_boundaries và col_boundaries cho 1 trang, tự động căn chỉnh lại
    nếu trang scan lệch so với chuẩn chung. Trả về TẤT CẢ hàng thô (kể cả
    header nếu có) — việc lọc header dựa vào nội dung từng hàng
    (xem find_data_row_indices() trong cell_readers.py), không dựa vào số
    trang hay số hàng cố định.
    """
    if pad is None:
        pad = int(8 * _DPI_SCALE)

    col_boundaries, col_src = align_col_boundaries(x_lines_page, col_global)

    used_lines = y_lines_page
    row_boundaries = [y - pad for y in used_lines]

    if _should_append_trailing_row(used_lines, img_height):
        row_boundaries.append(img_height)

    return row_boundaries, col_boundaries, col_src
