"""
PDF → ảnh và phát hiện cấu trúc bảng (đường kẻ ngang/dọc).
Module này KHÔNG chứa OCR; chỉ trả về toạ độ pixel để cell_readers.py dùng khi crop từng ô.
"""

from __future__ import annotations

import itertools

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
    Đo góc lệch (độ) của trang scan bằng Hough Transform trên các đường kẻ
    ngang của bảng. Trả về góc trung vị của các đường gần ngang tìm được,
    hoặc 0.0 nếu không đủ đường để ước lượng đáng tin (< 5 đường).

    minLineLength=w//15 (không phải w//3) — cố tình nới lỏng để vẫn bắt được
    khi đường kẻ bảng bị đứt đoạn (scan chất lượng thấp): ngưỡng quá chặt sẽ
    không tìm được đoạn nào đủ dài, luôn trả 0.0 dù trang lệch thật, khiến
    _deskew_image() bỏ qua và độ nghiêng dư đó phá vỡ detect_line_boundaries()
    (kernel ngang chỉ cao 1px, rất nhạy với nghiêng). Đã kiểm chứng ngưỡng
    nới lỏng này không gây dương tính giả trên trang không lệch thật.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    w = thresh.shape[1]

    lines = cv2.HoughLinesP(
        thresh, 1, np.pi / 180, threshold=100,
        minLineLength=w // 15, maxLineGap=10,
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


def _deskew_image(img_pil: Image.Image, max_angle: float = 8.0, max_iterations: int = 3) -> Image.Image:
    """
    Xoay ảnh để chỉnh thẳng khi trang scan bị lệch — xử lý đối xứng cả nghiêng
    trái (góc âm) lẫn nghiêng phải (góc dương). Không xoay nếu góc quá nhỏ
    (không đáng kể) hoặc tổng góc đã xoay vượt max_angle (khả năng đo sai
    hơn là lệch thật).

    Đo + xoay LẶP LẠI tối đa max_iterations lần thay vì chỉ 1 lần: ở góc lệch
    lớn, 1 lần đo có thể ước lượng thiếu, để lại độ nghiêng dư đủ phá vỡ
    detect_line_boundaries() (kernel dò đường kẻ ngang rất nhạy với nghiêng).
    Đo lại góc dư sau mỗi lần xoay, dừng khi góc dư < 0.05° hoặc hết lượt.
    """
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    center = (w / 2, h / 2)

    total_angle = 0.0
    for _ in range(max_iterations):
        angle = _detect_skew_angle(img_bgr)
        if abs(angle) < 0.05:
            break
        if abs(total_angle + angle) > max_angle:
            break
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        img_bgr = cv2.warpAffine(
            img_bgr, rotation_matrix, (w, h),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        )
        total_angle += angle

    if total_angle == 0.0:
        return img_pil
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def get_total_page_count(pdf_path: str, poppler_path: str | None = None) -> int:
    """
    Đếm tổng số trang PDF bằng poppler pdfinfo — KHÔNG render ảnh, rẻ hơn
    nhiều so với convert_from_path() toàn bộ file. Dùng để biết PDF có vượt
    MAX_PAGES hay không (main.py cần con số này để cảnh báo người dùng biết
    bao nhiêu trang bị bỏ qua — convert_pdf_to_images() tự cắt bớt nhưng
    không tự báo cho người dùng).
    """
    kwargs: dict = {}
    if poppler_path is not None:
        kwargs["poppler_path"] = poppler_path
    info = pdf2image.pdfinfo_from_path(pdf_path, **kwargs)
    return int(info["Pages"])


def convert_pdf_to_images(
    pdf_path: str, poppler_path: str | None = None, max_pages: int = MAX_PAGES
) -> list[Image.Image]:
    """
    Chuyển tối đa `max_pages` trang đầu của PDF (mặc định MAX_PAGES) thành
    list ảnh RGB ở DPI đã cấu hình, tự động chỉnh thẳng (deskew) từng trang.
    PDF dài hơn không báo lỗi — chỉ convert đúng số trang yêu cầu (không tốn
    công render các trang không dùng tới). poppler_path: thư mục chứa binary
    poppler (cần trên Windows; None nếu poppler đã có sẵn trong PATH).
    """
    last_page = max(1, min(max_pages, MAX_PAGES))
    kwargs: dict = {"dpi": DPI, "last_page": last_page}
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

    # Kích thước kernel morphology (w//40, h//40 — trước đây w//25, h//20):
    # kernel càng lớn càng đòi hỏi đường kẻ phải LIÊN TỤC một đoạn dài mới
    # "sống sót" qua bước erosion (MORPH_OPEN). Đã xác nhận thực tế: 1 số
    # file PDF (scan chất lượng thấp hơn, đường kẻ bị đứt đoạn thay vì liền
    # mạch — VD khuvuc17.pdf) có đường kẻ dọc dài nhất chỉ ~220px trong khi
    # kernel cũ h//20 đòi hỏi ≥124px liên tục mới qua được, khiến hầu hết
    # đường kẻ bị erosion xoá sạch → dò được 5/15 đường thay vì đủ 15 (số
    # trang dài hơn còn dò được 0 đường kẻ ngang, mất trắng cấu trúc bảng).
    # Không phải lỗi do ngưỡng nhị phân hoá (đã thử OTSU tự động, còn tệ hơn)
    # — đây là do đường kẻ đứt đoạn thật, không phải mờ/nhạt. Kernel nhỏ hơn
    # (w//40, h//40) cho phép cộng dồn nhiều đoạn ngắn thay vì đòi 1 đoạn dài
    # duy nhất — test trên 2 file thật (khuvuc15, khuvuc17): khuvuc17 dò đủ
    # 15/15 đường dọc cả 2 trang (trước đó 5 và 1), khuvuc15 không bị ảnh
    # hưởng xấu (vẫn 15/15, chỉ dư nhiều nhất 1 đường ngang thừa — dòng thừa
    # mảnh không có nội dung sẽ tự bị lọc bởi find_data_row_indices trong
    # cell_readers.py, không gây sai lệch dữ liệu).
    # Đường ngang: morphology open theo chiều ngang, sum theo hàng
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 40, 1))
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

    # Đường dọc: morphology open theo chiều dọc, sum theo cột (xem ghi chú
    # kernel ở đường ngang phía trên — cùng lý do, cùng đổi 20 -> 40).
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 40))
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

    # KHÔNG lọc nhiễu lề theo vị trí pixel cố định (đã thử — bỏ, xem lịch sử
    # commit): 1 file có đường kẻ bảng THẬT nằm rất gần mép ảnh (VD
    # khuvuc15.pdf, mép phải chỉ cách rìa ảnh 38px), trong khi file khác có
    # vệt mờ rác lại nằm gần mép y hệt vậy (VD khuvuc16.pdf, vệt mờ cách rìa
    # ảnh ~38px) — không thể phân biệt "đường thật gần mép" với "rác gần mép"
    # chỉ dựa vào khoảng cách tới rìa ảnh, mọi ngưỡng cố định đều có file thật
    # bị vỡ. Việc loại rác đường kẻ (dù nằm ở đâu quanh bảng) do đó dồn hẳn
    # vào xác thực bằng NỘI DUNG OCR (core/cell_readers.choose_column_alignment,
    # luôn chạy cho mọi trang — xem ocr_pipeline._ocr_one_page) — đáng tin cậy
    # hơn hẳn mọi phỏng đoán dựa trên đặc điểm hình ảnh (vị trí/độ dày/độ đậm).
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


_MAX_EDGE_DROP = 3  # xem ghi chú trong get_col_boundary_candidates()


def get_col_boundary_candidates(
    x_lines_page: list[int], col_global: list[int]
) -> list[tuple[list[int], str]]:
    """
    Sinh TẤT CẢ giả thuyết hợp lý về vị trí NUM_COLS+1 đường kẻ cột thật của
    trang — đếm đủ số đường kẻ KHÔNG đồng nghĩa vị trí đúng (rác lề + thiếu
    đường mép có thể triệt tiêu nhau về số lượng). KHÔNG tự chọn giả thuyết
    nào đúng — việc xác thực bằng nội dung OCR thuộc về
    cell_readers.choose_column_alignment() (luôn được gọi cho mọi trang).

    Chiến lược: rác (vệt mờ/bóng gáy) luôn tập trung ở 1 đầu (trái hoặc
    phải). Thử bỏ 0..3 điểm ở đầu và/hoặc cuối x_lines_page; nếu phần còn
    lại vừa đúng NUM_COLS+1 thì dùng thẳng, thiếu đúng 1 thì ngoại suy thêm
    (_local_gap_candidates). Luôn có 1 phương án affine toàn cục dự phòng
    cuối danh sách. Trả về [] nếu không đủ dữ liệu để suy luận.
    """
    n = len(col_global)
    k = len(x_lines_page)
    if k < 2:
        return []

    candidates: list[tuple[list[int], str]] = []
    if k == n:
        candidates.append((list(x_lines_page), "per-page"))

    max_drop = min(_MAX_EDGE_DROP, k - 2)
    for drop_front in range(0, max_drop + 1):
        for drop_back in range(0, max_drop + 1):
            if drop_front == 0 and drop_back == 0:
                continue  # đã xét ở "per-page" (nếu k==n) hoặc sẽ xét ở nhánh k!=n bên dưới
            end = k - drop_back if drop_back else k
            remaining = x_lines_page[drop_front:end]
            m = len(remaining)
            if m < 2:
                continue
            tag = f"drop(dau={drop_front},cuoi={drop_back})"
            if m == n:
                candidates.append((list(remaining), tag))
            elif m == n - 1:
                for aligned, glabel in _local_gap_candidates(remaining, n):
                    candidates.append((aligned, f"{tag}+{glabel}"))

    # k != n mà không rơi vào vòng lặp trên (m==k không đổi khi drop=0) — vẫn
    # cần xét chính x_lines_page nguyên bản khi thiếu/thừa vượt quá max_drop.
    if k != n and k >= 2:
        if k == n - 1:
            candidates = _local_gap_candidates(x_lines_page, n) + candidates
        elif k < n:
            scored: list[tuple[list[int], str, float]] = []
            for start in range(0, n - k + 1):
                subset = col_global[start:start + k]
                scale, offset, residual = _fit_affine(x_lines_page, subset)
                aligned = [int(g * scale + offset) for g in col_global]
                scored.append((aligned, f"aligned(subset,n={k},thieu_truoc_diem={start})", residual))
            scored.sort(key=lambda c: c[2])
            candidates += [(aligned, label) for aligned, label, _ in scored]

    # Dự phòng cuối cùng: affine toàn cục theo điểm đầu/cuối — dùng khi không
    # giả thuyết nào ở trên xác thực được bằng nội dung.
    scale, offset, _ = _fit_affine([x_lines_page[0], x_lines_page[-1]], [col_global[0], col_global[-1]])
    aligned = [int(g * scale + offset) for g in col_global]
    candidates.append((aligned, f"aligned(n={k},fallback)"))

    return candidates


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

    # col_global chỉ là ĐIỂM KHỞI ĐẦU/tham chiếu hình học — không phải kết
    # quả cuối. Vị trí cột thật của TỪNG trang luôn được xác thực lại bằng
    # nội dung OCR (cell_readers.choose_column_alignment(), chạy bắt buộc
    # cho mọi trang — xem ocr_pipeline._ocr_one_page), nên dù col_global có
    # lệch (VD do các trang "vừa đủ 15 đường" trùng hợp đều lệch cùng kiểu)
    # vẫn không làm sai kết quả cuối, chỉ ảnh hưởng chất lượng đoán ban đầu.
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
