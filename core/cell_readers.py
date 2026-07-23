"""
Đọc từng loại ô (STT, tên, ngày sinh, checkbox, CCCD, dân tộc, địa chỉ, ghi
chú) từ ảnh trang đã biết row_boundaries/col_boundaries (từ pdf_pipeline.py),
dùng OcrEngine (ocr_engine.py) để OCR theo batch — không gọi OCR từng ô một.

Không chứa quy tắc chuẩn hoá nội dung (đó là việc của text_cleaning.py) —
module này chỉ trả về text thô + confidence mỗi ô, cộng với việc xác định
hàng nào là dữ liệu thật (không phải header).

Thứ tự cột (0-based, khớp col_boundaries có 15 mốc = 14 cột):
0 STT | 1 Họ và tên | 2 Ngày sinh | 3 Nam | 4 Nữ | 5 CCCD | 6 Dân tộc
7 Thường trú | 8 Tạm trú | 9 Nơi ở hiện tại | 10 Bầu cử ĐBQH
11 Tỉnh/TP | 12 Xã/Phường | 13 Ghi chú
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from core.ocr_engine import CellOcrResult, OcrEngine
from core.text_cleaning import (
    clean_cccd,
    clean_checkbox,
    clean_date,
    clean_ethnic,
    clean_ghi_chu,
    clean_name,
    clean_text,
    normalize_cccd_pattern,
)

_STT_ALLOWLIST = "0123456789"
_DATE_ALLOWLIST = "0123456789/"
_CCCD_ALLOWLIST = "0123456789xX"
_CHECKBOX_ALLOWLIST = "xX"

# Nhãn header gốc (từ ConvertTool.py: SINGLE_COLS, SUB_HEADERS, GROUP_HEADERS)
# — dùng để loại hàng header lọt qua bộ lọc STT. So khớp theo dạng đã bỏ dấu,
# uppercase, gộp khoảng trắng.
_HEADER_LABELS_RAW = [
    "STT", "Họ và tên", "Ngày tháng năm sinh", "Nam", "Nữ", "Số căn cước",
    "Dân tộc", "Bầu cử ĐBQH", "Ghi chú", "Nơi cư trú", "Bầu cử đại biểu",
    "Thường trú", "Tạm trú", "Nơi ở hiện tại", "Tỉnh, thành phố", "Xã/phường, đặc khu",
]


def _normalize_for_match(text: str) -> str:
    """
    Chuẩn hoá text để so khớp: bỏ dấu tiếng Việt, gộp khoảng trắng, uppercase,
    bỏ dấu câu.
    """
    base = unicodedata.normalize("NFD", text.replace("\n", " "))
    base = "".join(c for c in base if unicodedata.category(c) != "Mn")
    base = base.replace("Đ", "D").replace("đ", "d")
    base = re.sub(r"[^\w\s]", " ", base)  # bỏ dấu câu (,/() ...) — chỉ giữ chữ/số/khoảng trắng
    return re.sub(r"\s+", " ", base).strip().upper()


_HEADER_LABELS_NORM = {_normalize_for_match(label) for label in _HEADER_LABELS_RAW}
# Chỉ dùng nhãn ≥2 từ để so khớp theo token — nhãn 1 từ như "NAM"/"NỮ"/"STT"
# dễ trùng ngẫu nhiên với tên người thật (VD "NGUYỄN VĂN NAM"), sẽ loại nhầm
# dữ liệu hợp lệ nếu đưa vào so khớp.
_MULTI_WORD_HEADER_LABELS = {label for label in _HEADER_LABELS_NORM if len(label.split()) >= 2}
_COL_NUMBER_PATTERN = re.compile(r"^\(\s*\d+[a-z]?\s*\)$")


@dataclass
class RowCells:
    """
    Kết quả OCR thô 1 hàng — 14 CellOcrResult, chỉ số khớp thứ tự cột ở trên.
    """

    cells: list[CellOcrResult] = field(default_factory=list)

    def text(self, col: int) -> str:
        """Trả về text của ô tại chỉ số cột `col` (rỗng nếu ngoài phạm vi)."""
        return self.cells[col].text if col < len(self.cells) else ""


def _crop(img_np: np.ndarray, y1: int, y2: int, x1: int, x2: int, pad: int = 0) -> np.ndarray:
    """
    Cắt 1 vùng ảnh theo toạ độ [y1:y2, x1:x2], đệm thêm `pad` px mỗi phía
    (giới hạn trong biên ảnh).
    """
    h, w = img_np.shape[:2]
    y1 = max(0, y1 - pad)
    y2 = min(h, y2 + pad)
    x1 = max(0, x1 - pad)
    x2 = min(w, x2 + pad)
    return img_np[y1:y2, x1:x2]


def _to_bgr(img_np_rgb: np.ndarray) -> np.ndarray:
    """Chuyển ảnh numpy từ RGB sang BGR (định dạng OpenCV/EasyOCR cần)."""
    return cv2.cvtColor(img_np_rgb, cv2.COLOR_RGB2BGR)


# ---- Xác định hàng nào là dữ liệu thật (không phải header) ----
# Auto-detect theo nội dung, không dùng số hàng header cố định vì số hàng
# header khác nhau giữa các mẫu PDF.

def _looks_like_header_label(text: str) -> bool:
    """
    True nếu text khớp 1 nhãn header đã biết (so khớp theo token, chịu được
    rác dư trong OCR), hoặc khớp dạng số cột như "(1)", "(7a)".
    """
    if _COL_NUMBER_PATTERN.match(text.strip()):
        return True

    norm = _normalize_for_match(text)
    if not norm:
        return False

    tokens = set(norm.split())
    for label in _MULTI_WORD_HEADER_LABELS:
        label_tokens = set(label.split())
        overlap = tokens & label_tokens
        if len(overlap) >= 2 and len(overlap) / len(label_tokens) >= 0.6:
            return True
    return False


_NAME_LABEL_NORM = "HO VA TEN"  # "Họ và tên" sau khi bỏ dấu/uppercase, dùng so khớp mờ
_NAME_LABEL_FUZZY_CUTOFF = 0.6


def choose_column_alignment(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    candidates: list[tuple[list[int], str]],
    num_probe_rows: int = 5,
) -> tuple[list[int], str]:
    """
    Chọn đúng giả thuyết cột trong số nhiều giả thuyết mà
    pdf_pipeline.get_col_boundary_candidates() trả về, bằng cách OCR thử vài
    hàng đầu của trang (header luôn nằm ở đó) theo từng giả thuyết: cột 0
    phải khớp CHÍNH XÁC "STT", cột 1 phải khớp MỜ (difflib, chịu OCR lệch
    dấu) với "Họ và tên".

    Nếu chỉ có 1 giả thuyết: trả về luôn, không OCR. Nếu không giả thuyết nào
    khớp (VD trang không có header): dùng giả thuyết khớp hình học tốt nhất
    làm dự phòng, đánh dấu rõ trong nhãn để biết đây là kết quả chưa xác thực.
    """
    if len(candidates) <= 1:
        return candidates[0] if candidates else ([], "no-candidates")

    n_rows = min(num_probe_rows, len(row_boundaries) - 1)
    if n_rows <= 0:
        return candidates[0][0], f"{candidates[0][1]}+khong_co_hang_de_xac_thuc"

    for aligned, label in candidates:
        col0_crops = [
            _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], aligned[0], aligned[1], pad=5))
            for i in range(n_rows)
        ]
        col1_crops = [
            _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], aligned[1], aligned[2], pad=5))
            for i in range(n_rows)
        ]
        col0_results = engine.batch_read_generic(col0_crops, allowlist=None)
        col1_results = engine.batch_read_generic(col1_crops, allowlist=None)

        col0_has_stt = any(_normalize_for_match(r.text) == "STT" for r in col0_results)
        col1_has_name = any(
            difflib.SequenceMatcher(None, _normalize_for_match(r.text), _NAME_LABEL_NORM).ratio()
            >= _NAME_LABEL_FUZZY_CUTOFF
            for r in col1_results
        )

        if col0_has_stt and col1_has_name:
            return aligned, f"{label}+xacthuc_noidung"

    aligned, label = candidates[0]
    return aligned, f"{label}+KHONG_xacthuc_duoc"


def find_data_row_indices(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    col_boundaries: list[int],
) -> list[int]:
    """
    Xác định hàng nào là dữ liệu thật (không phải header): OCR cột STT và cột
    Tên cho mọi hàng, coi là dữ liệu nếu ít nhất 1 trong 2 không rỗng và
    không khớp nhãn header — không đòi hỏi riêng STT phải hợp lệ (STT là cột
    OCR kém tin cậy nhất).
    """
    num_rows = len(row_boundaries) - 1
    if num_rows <= 0:
        return []

    x1_stt, x2_stt = col_boundaries[0], col_boundaries[1]
    stt_crops = [
        _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1_stt, x2_stt, pad=5))
        for i in range(num_rows)
    ]
    stt_crops_scaled = [
        cv2.resize(c, (c.shape[1] * 4, c.shape[0] * 4), interpolation=cv2.INTER_CUBIC) for c in stt_crops
    ]
    stt_results = engine.batch_read_generic(stt_crops_scaled, allowlist=_STT_ALLOWLIST)

    x1_name, x2_name = col_boundaries[1], col_boundaries[2]
    name_crops = [
        _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1_name, x2_name, pad=5))
        for i in range(num_rows)
    ]
    name_results = engine.batch_read_generic(name_crops, allowlist=None)

    data_rows = []
    for i, (stt_r, name_r) in enumerate(zip(stt_results, name_results)):
        stt_text = stt_r.text.strip()
        name_text = name_r.text.strip()
        if not stt_text and not name_text:
            continue  # hàng trống hoàn toàn — chắc chắn không phải dữ liệu
        if _looks_like_header_label(name_text) or _looks_like_header_label(stt_text):
            continue  # khớp nhãn header hoặc dạng số cột "(1)", "(7a)"...
        data_rows.append(i)
    return data_rows


# ---- Cột đơn giản: STT, ngày sinh, CCCD, dân tộc — 1 dòng, không cần tiếng Việt có dấu ----
def read_simple_column(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    row_indices: list[int],
    x1: int,
    x2: int,
    allowlist: str | None = None,
    pad: int = 5,
    scale: int = 3,
) -> list[CellOcrResult]:
    """
    OCR 1 cột đơn giản (1 dòng, không cần dấu tiếng Việt) bằng 1 batch call,
    có phóng to ảnh trước khi OCR để tăng độ chính xác với chữ nhỏ.
    """
    crops = [
        _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1, x2, pad=pad))
        for i in row_indices
    ]
    scaled = [
        cv2.resize(c, (c.shape[1] * scale, c.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
        for c in crops
    ]
    return engine.batch_read_generic(scaled, allowlist=allowlist)


def read_stt_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """OCR cột STT (phóng to 4x, chỉ nhận chữ số)."""
    x1, x2 = col_boundaries[0], col_boundaries[1]
    return read_simple_column(
        engine, img_np_rgb, row_boundaries, row_indices, x1, x2, allowlist=_STT_ALLOWLIST, scale=4
    )


def read_date_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """OCR cột ngày tháng năm sinh (chỉ nhận chữ số và dấu '/')."""
    x1, x2 = col_boundaries[2], col_boundaries[3]
    return read_simple_column(engine, img_np_rgb, row_boundaries, row_indices, x1, x2, allowlist=_DATE_ALLOWLIST)


def read_cccd_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """OCR cột số căn cước (chỉ nhận chữ số và x/X)."""
    x1, x2 = col_boundaries[5], col_boundaries[6]
    return read_simple_column(engine, img_np_rgb, row_boundaries, row_indices, x1, x2, allowlist=_CCCD_ALLOWLIST)


def read_ethnic_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """OCR cột dân tộc."""
    x1, x2 = col_boundaries[6], col_boundaries[7]
    return read_simple_column(engine, img_np_rgb, row_boundaries, row_indices, x1, x2, allowlist=None)


def read_ghichu_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """OCR cột ghi chú."""
    x1, x2 = col_boundaries[13], col_boundaries[14]
    return read_simple_column(engine, img_np_rgb, row_boundaries, row_indices, x1, x2, allowlist=None)


# ---- Checkbox: Nam, Nữ, Bầu cử ĐBQH, Tỉnh/TP, Xã/Phường ----
_CLAHE_CHECKBOX = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(2, 2))


def _checkbox_variants(cell_bgr: np.ndarray) -> list[np.ndarray]:
    """
    Tạo 4 biến thể ảnh (CLAHE, Otsu, đảo Otsu, ảnh gốc) từ 1 ô checkbox đã
    scale 4x — giúp bắt được dấu X mờ/nhỏ mà 1 biến thể đơn lẻ hay bỏ sót.
    """
    scaled = cv2.resize(cell_bgr, (cell_bgr.shape[1] * 4, cell_bgr.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    gray_clahe = _CLAHE_CHECKBOX.apply(gray)
    _, gray_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    gray_inv = cv2.bitwise_not(gray_otsu)
    return [gray_clahe, gray_otsu, gray_inv, scaled]


def read_checkbox_column(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    row_indices: list[int],
    x1: int,
    x2: int,
) -> list[CellOcrResult]:
    """
    OCR 1 cột checkbox: scale 4x + 4 biến thể ảnh + ngưỡng thấp (dấu X mờ/nhỏ
    cần ngưỡng detect thấp hơn mặc định EasyOCR), vote theo hàng — bất kỳ
    biến thể nào detect ra 'X' thì hàng đó được coi là 'X', confidence lấy
    giá trị cao nhất trong các biến thể detect ra X.
    """
    crops = [
        _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1, x2, pad=8))
        for i in row_indices
    ]

    variant_images: list[np.ndarray] = []
    variant_owner: list[int] = []  # chỉ số hàng (trong crops) mà mỗi biến thể thuộc về
    for row_idx, crop in enumerate(crops):
        if crop.size == 0 or min(crop.shape[:2]) < 2:
            continue
        for variant in _checkbox_variants(crop):
            variant_images.append(variant)
            variant_owner.append(row_idx)

    if not variant_images:
        return [CellOcrResult(text="", confidence=0.0) for _ in crops]

    variant_results = engine.batch_read_generic(
        variant_images,
        allowlist=_CHECKBOX_ALLOWLIST,
        text_threshold=0.2,
        low_text=0.1,
        contrast_ths=0.01,
        adjust_contrast=0.9,
    )

    best_x_conf: dict[int, float] = {}
    best_any_conf: dict[int, float] = {}
    for owner, result in zip(variant_owner, variant_results):
        text = result.text.strip().lower()
        if text and result.confidence > best_any_conf.get(owner, 0.0):
            best_any_conf[owner] = result.confidence
        if text == "x" and result.confidence > best_x_conf.get(owner, 0.0):
            best_x_conf[owner] = result.confidence

    final: list[CellOcrResult] = []
    for row_idx in range(len(crops)):
        if row_idx in best_x_conf:
            final.append(CellOcrResult(text="X", confidence=best_x_conf[row_idx]))
        else:
            # Không detect được X ở biến thể nào — rỗng, confidence lấy từ
            # bằng chứng "không phải X" mạnh nhất (nếu có) để không luôn là 0.
            final.append(CellOcrResult(text="", confidence=best_any_conf.get(row_idx, 0.0)))
    return final


def read_checkbox_columns(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    row_indices: list[int],
    col_ranges: list[tuple[int, int]],
) -> list[list[CellOcrResult]]:
    """
    Như read_checkbox_column(), nhưng OCR NHIỀU cột checkbox cùng lúc bằng
    ĐÚNG 1 lệnh batch_read_generic (thay vì 1 lệnh riêng mỗi cột) — 5 cột
    checkbox/trang (Nam, Nữ, ĐBQH, Tỉnh, Xã) trước đây gọi model 5 lần riêng,
    mỗi lần chỉ vài chục ảnh; gộp lại giảm số lần gọi model, giữ nguyên logic
    vote theo biến thể/độ tin cậy của read_checkbox_column().

    Trả về list theo thứ tự col_ranges, mỗi phần tử là list[CellOcrResult]
    theo thứ tự row_indices.
    """
    n_cols = len(col_ranges)
    n_rows = len(row_indices)

    variant_images: list[np.ndarray] = []
    variant_owner: list[tuple[int, int]] = []  # (chỉ số cột, chỉ số hàng trong row_indices)
    for col_idx, (x1, x2) in enumerate(col_ranges):
        for row_pos, i in enumerate(row_indices):
            crop = _to_bgr(_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1, x2, pad=8))
            if crop.size == 0 or min(crop.shape[:2]) < 2:
                continue
            for variant in _checkbox_variants(crop):
                variant_images.append(variant)
                variant_owner.append((col_idx, row_pos))

    if not variant_images:
        return [[CellOcrResult(text="", confidence=0.0) for _ in range(n_rows)] for _ in range(n_cols)]

    variant_results = engine.batch_read_generic(
        variant_images,
        allowlist=_CHECKBOX_ALLOWLIST,
        text_threshold=0.2,
        low_text=0.1,
        contrast_ths=0.01,
        adjust_contrast=0.9,
    )

    best_x_conf: dict[tuple[int, int], float] = {}
    best_any_conf: dict[tuple[int, int], float] = {}
    for owner, result in zip(variant_owner, variant_results):
        text = result.text.strip().lower()
        if text and result.confidence > best_any_conf.get(owner, 0.0):
            best_any_conf[owner] = result.confidence
        if text == "x" and result.confidence > best_x_conf.get(owner, 0.0):
            best_x_conf[owner] = result.confidence

    final: list[list[CellOcrResult]] = []
    for col_idx in range(n_cols):
        col_results = []
        for row_pos in range(n_rows):
            key = (col_idx, row_pos)
            if key in best_x_conf:
                col_results.append(CellOcrResult(text="X", confidence=best_x_conf[key]))
            else:
                col_results.append(CellOcrResult(text="", confidence=best_any_conf.get(key, 0.0)))
        final.append(col_results)
    return final


# ---- Cột nhiều dòng, cần tiếng Việt có dấu: Họ và tên, Thường trú/Tạm trú/Nơi ở hiện tại ----
def _group_boxes_into_lines(
    boxes: list[tuple[int, int, int, int]], cell_height: int, y_tolerance_ratio: float = 0.15
) -> list[tuple[int, int, int, int]]:
    """
    Gộp các bounding box cùng 1 dòng (theo tâm Y gần nhau) thành 1 box, sắp
    xếp theo thứ tự đọc từ trên xuống. boxes: list (x1, x2, y1, y2).
    """
    if not boxes:
        return []

    tol = cell_height * y_tolerance_ratio
    items = sorted(boxes, key=lambda b: (b[2] + b[3]) / 2)  # sort theo tâm Y

    lines: list[list[tuple[int, int, int, int]]] = []
    for box in items:
        cy = (box[2] + box[3]) / 2
        placed = False
        for line in lines:
            line_cy = sum((b[2] + b[3]) / 2 for b in line) / len(line)
            if abs(cy - line_cy) <= tol:
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    merged = []
    for line in lines:
        x1 = min(b[0] for b in line)
        x2 = max(b[1] for b in line)
        y1 = min(b[2] for b in line)
        y2 = max(b[3] for b in line)
        merged.append((x1, x2, y1, y2))
    return merged


def _is_blank_cell(img_rgb: np.ndarray, ink_ratio_threshold: float = 0.05, border_margin: int = 20) -> bool:
    """
    True nếu ô gần như trắng tinh (tỉ lệ pixel có mực dưới ngưỡng) — dùng để
    chặn việc ép VietOCR đọc chữ trên ô thực sự trống (VietOCR là mô hình
    sinh chữ, không có khả năng trả lời "không có gì ở đây").
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
    h, w = gray.shape[:2]
    m = border_margin
    if h > 2 * m and w > 2 * m:
        gray = gray[m:h - m, m:w - m]
    if gray.size == 0:
        return True
    ink_pixels = np.sum(gray < 200)
    return (ink_pixels / gray.size) < ink_ratio_threshold


def read_multiline_vietnamese_column(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    row_indices: list[int],
    x1: int,
    x2: int,
    pad: int = 10,
) -> list[CellOcrResult]:
    """
    OCR 1 cột có thể nhiều dòng/ô (Tên, Địa chỉ) bằng pipeline 2 tầng: detect
    bbox trên toàn bộ ô của cột trong 1 batch, gộp bbox theo dòng, rồi OCR
    tất cả dòng của cả cột bằng 1 batch call VietOCR duy nhất.

    Fallback: ô không detect được bbox nào nhưng không trống thì dùng nguyên
    cả ô làm 1 dòng; ô thật sự trống thì bỏ qua, không ép VietOCR đoán chữ.
    """
    crops_rgb = [
        _crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1, x2, pad=pad)
        for i in row_indices
    ]
    if not crops_rgb:
        return []

    crops_bgr = [_to_bgr(c) for c in crops_rgb]
    boxes_per_cell = engine.batch_detect_lines(crops_bgr)

    # Với mỗi ô: gộp bbox thành dòng, tính vùng crop dòng (PIL) để đưa vào VietOCR.
    line_images: list[Image.Image] = []
    line_owner: list[int] = []  # chỉ số ô (trong crops_rgb) mà mỗi dòng thuộc về

    for cell_idx, (cell_rgb, boxes) in enumerate(zip(crops_rgb, boxes_per_cell)):
        cell_h = cell_rgb.shape[0]
        lines = _group_boxes_into_lines(boxes, cell_h)
        if not lines:
            if _is_blank_cell(cell_rgb):
                continue  # ô trống thật — để rỗng, KHÔNG ép VietOCR đoán chữ
            line_images.append(Image.fromarray(cell_rgb))
            line_owner.append(cell_idx)
            continue
        for (lx1, lx2, ly1, ly2) in lines:
            line_crop = _crop(cell_rgb, ly1, ly2, lx1, lx2, pad=2)
            if line_crop.size == 0:
                continue
            if _is_blank_cell(line_crop):
                continue  # detect() bắt nhầm viền bảng/vệt mực nhạt thành "1 dòng chữ"
            line_images.append(Image.fromarray(line_crop))
            line_owner.append(cell_idx)

    if engine.viet_predictor is None:
        # VietOCR không khởi động được — fallback sang EasyOCR thường trên
        # nguyên cả ô (tách dòng chỉ có ý nghĩa khi ghép với VietOCR).
        return engine.batch_read_generic(crops_bgr, allowlist=None)

    line_results = engine.batch_read_vietnamese(line_images)

    # Gộp kết quả các dòng lại theo từng ô, giữ confidence thấp nhất trong ô.
    per_cell_texts: list[list[str]] = [[] for _ in crops_rgb]
    per_cell_confs: list[list[float]] = [[] for _ in crops_rgb]
    for owner, result in zip(line_owner, line_results):
        per_cell_texts[owner].append(result.text)
        per_cell_confs[owner].append(result.confidence)

    final: list[CellOcrResult] = []
    for texts, confs in zip(per_cell_texts, per_cell_confs):
        if not texts:
            final.append(CellOcrResult(text="", confidence=0.0))
            continue
        final.append(CellOcrResult(text=" ".join(t for t in texts if t), confidence=min(confs)))
    return final


def read_name_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """OCR cột Họ và tên (nhiều dòng, tiếng Việt có dấu)."""
    x1, x2 = col_boundaries[1], col_boundaries[2]
    return read_multiline_vietnamese_column(engine, img_np_rgb, row_boundaries, row_indices, x1, x2, pad=6)


def read_address_columns(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries):
    """
    OCR 3 cột địa chỉ (Thường trú, Tạm trú, Nơi ở hiện tại) — trả về list 3
    phần tử, mỗi phần tử là list[CellOcrResult] theo row_indices.
    """
    results = []
    for ci in (7, 8, 9):
        x1, x2 = col_boundaries[ci], col_boundaries[ci + 1]
        results.append(
            read_multiline_vietnamese_column(engine, img_np_rgb, row_boundaries, row_indices, x1, x2, pad=12)
        )
    return results


# ---- Gộp toàn bộ cột thành list[RowCells] cho 1 trang ----
def _apply_clean(results: list[CellOcrResult], clean_fn) -> list[CellOcrResult]:
    """
    Áp dụng 1 hàm clean_* (text_cleaning.py) lên text của mỗi CellOcrResult,
    giữ nguyên confidence.
    """
    cleaned = []
    for r in results:
        try:
            new_text = clean_fn(r.text)
        except Exception:
            new_text = r.text  # cleaning lỗi trên input bất thường → giữ nguyên, không sập pipeline
        cleaned.append(CellOcrResult(text=new_text, confidence=r.confidence))
    return cleaned


def _clean_name_vietocr(text: str) -> str:
    """Làm sạch text tên đọc từ VietOCR."""
    return clean_name(text, vietocr_mode=True)


_FEMALE_MARKERS = {"THỊ", "THI"}
_MALE_MARKERS = {
    "VĂN", "VAN", "HỮU", "HUU", "ĐỨC", "DUC", "HOÀNG", "HOANG",
    "MINH", "QUỐC", "QUOC", "ANH", "HÙNG", "HUNG", "TUẤN", "TUAN",
    "TRUNG", "LONG", "KHOA", "PHÚC", "PHUC", "THÀNH", "THANH",
}


def _resolve_gender_conflict(
    name: list[CellOcrResult], nam: list[CellOcrResult], nu: list[CellOcrResult]
) -> tuple[list[CellOcrResult], list[CellOcrResult]]:
    """
    Xử lý trường hợp cả 2 cột Nam/Nữ đều detect ra 'X' (không thể đúng cả hai
    cùng lúc): dùng từ đệm trong tên để quyết định giữ cột nào ("THỊ" → nữ,
    các từ đệm nam phổ biến → nam, mặc định giữ Nam nếu không xác định được).
    """
    new_nam = list(nam)
    new_nu = list(nu)
    for i in range(len(name)):
        if new_nam[i].text != "X" or new_nu[i].text != "X":
            continue  # không xung đột, giữ nguyên
        tokens = name[i].text.upper().split()
        is_female = any(t in _FEMALE_MARKERS for t in tokens)
        is_male = any(t in _MALE_MARKERS for t in tokens)
        if is_female and not is_male:
            new_nam[i] = CellOcrResult(text="", confidence=new_nam[i].confidence)
        else:
            new_nu[i] = CellOcrResult(text="", confidence=new_nu[i].confidence)
    return new_nam, new_nu


def _flag_suspicious_date(cell: CellOcrResult) -> CellOcrResult:
    """
    Hạ confidence của ô ngày sinh nếu ngày chỉ có 1 chữ số (dạng nghi vấn —
    biểu mẫu gốc luôn in 2 chữ số, nên nhiều khả năng OCR đã làm rớt 1 số).
    """
    if not cell.text:
        return cell
    parts = cell.text.split("/")
    if len(parts) == 3 and len(parts[0]) == 1:
        return CellOcrResult(text=cell.text, confidence=min(cell.confidence, 0.30))
    return cell


def read_page(
    engine: OcrEngine,
    img_pil,
    row_boundaries: list[int],
    col_boundaries: list[int],
    region: dict | None = None,
) -> list[RowCells]:
    """
    Đọc toàn bộ 14 cột cho 1 trang, lọc ra các hàng dữ liệu thật rồi trả về
    list[RowCells]. region: dict đã load qua region_config.load_region() —
    nếu có, hoàn thiện địa danh cắt cụt trong 3 cột địa chỉ.
    """
    img_np_rgb = np.array(img_pil)

    row_indices = find_data_row_indices(engine, img_np_rgb, row_boundaries, col_boundaries)
    return read_page_given_row_indices(
        engine, img_np_rgb, row_boundaries, col_boundaries, row_indices, region
    )


def read_page_given_row_indices(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    col_boundaries: list[int],
    row_indices: list[int],
    region: dict | None = None,
    on_column: Callable[[str], None] | None = None,
) -> list[RowCells]:
    """
    Phần lõi của read_page(), tách riêng để tái dùng row_indices đã tính sẵn.
    OCR lần lượt từng cột (mỗi cột 1 batch call), áp dụng cleaning tổng quát
    (text_cleaning.py) rồi gộp lại thành list[RowCells].

    on_column(label): gọi ngay sau khi 1 cột OCR xong — dùng để log tiến độ
    cấp-cột khi cần chẩn đoán 1 trang chạy lâu đang kẹt ở đâu.
    """
    if not row_indices:
        return []

    def _mark(label: str):
        if on_column is not None:
            on_column(label)

    stt = read_stt_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("STT")
    name = read_name_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("Tên")
    date = read_date_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("Ngày sinh")
    cccd = read_cccd_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("CCCD")
    ethnic = read_ethnic_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("Dân tộc")
    thuong_tru, tam_tru, hien_tai = read_address_columns(
        engine, img_np_rgb, row_boundaries, row_indices, col_boundaries
    )
    _mark("Địa chỉ (Thường trú/Tạm trú/Nơi ở hiện tại)")
    # 5 cột checkbox (Nam, Nữ, ĐBQH, Tỉnh, Xã) gộp thành 1 lệnh batch OCR duy
    # nhất thay vì 5 lệnh riêng — mỗi lệnh gọi model là 1 lần nạp lại batch
    # qua detector, gộp lại giảm đáng kể số lần gọi model/trang.
    nam, nu, dbqh, tinh, xa = read_checkbox_columns(
        engine,
        img_np_rgb,
        row_boundaries,
        row_indices,
        [
            (col_boundaries[3], col_boundaries[4]),
            (col_boundaries[4], col_boundaries[5]),
            (col_boundaries[10], col_boundaries[11]),
            (col_boundaries[11], col_boundaries[12]),
            (col_boundaries[12], col_boundaries[13]),
        ],
    )
    _mark("Checkbox (Nam/Nữ/ĐBQH/Tỉnh/Xã)")
    ghi_chu = read_ghichu_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("Ghi chú")

    # ---- Cleaning tổng quát (text_cleaning.py) — không đụng địa danh ----
    name = _apply_clean(name, _clean_name_vietocr)
    date = _apply_clean(date, clean_date)
    date = [_flag_suspicious_date(c) for c in date]
    nam = _apply_clean(nam, clean_checkbox)
    nu = _apply_clean(nu, clean_checkbox)
    nam, nu = _resolve_gender_conflict(name, nam, nu)
    cccd = _apply_clean(cccd, lambda t: normalize_cccd_pattern(clean_cccd(t)))
    ethnic = _apply_clean(ethnic, clean_ethnic)
    # Địa chỉ: cleanup tổng quát trước (xoá rác đầu chuỗi), sau đó hoàn thiện
    # địa danh theo region config nếu có (Tỉnh/Phường) — KP/Ấp phức tạp để lại
    # cho address_cluster.py.
    thuong_tru = _apply_clean(thuong_tru, clean_text)
    tam_tru = _apply_clean(tam_tru, clean_text)
    hien_tai = _apply_clean(hien_tai, clean_text)
    if region is not None:
        from core.region_config import complete_address

        thuong_tru = _apply_clean(thuong_tru, lambda t: complete_address(t, region))
        tam_tru = _apply_clean(tam_tru, lambda t: complete_address(t, region))
        hien_tai = _apply_clean(hien_tai, lambda t: complete_address(t, region))
    dbqh = _apply_clean(dbqh, clean_checkbox)
    tinh = _apply_clean(tinh, clean_checkbox)
    xa = _apply_clean(xa, clean_checkbox)
    ghi_chu = _apply_clean(ghi_chu, clean_ghi_chu)

    rows: list[RowCells] = []
    for i in range(len(row_indices)):
        cells = [
            stt[i], name[i], date[i], nam[i], nu[i], cccd[i], ethnic[i],
            thuong_tru[i], tam_tru[i], hien_tai[i], dbqh[i], tinh[i], xa[i], ghi_chu[i],
        ]
        rows.append(RowCells(cells=cells))
    return rows
