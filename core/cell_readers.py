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

CHỈ 9 cột được OCR thật để tối ưu thời gian chạy (theo yêu cầu): Họ và tên,
Ngày sinh, Nam, Nữ, CCCD, Dân tộc, Thường trú, Tạm trú, Nơi ở hiện tại — 3 cột
địa chỉ đều OCR vì cử tri có thể chỉ khai đúng 1 trong 3 cột (VD chỉ có Nơi ở
hiện tại, không có Thường trú) — bỏ OCR 1 trong 3 sẽ mất trắng địa chỉ của
nhóm cử tri chỉ khai ở cột đó. Các cột còn lại (STT, Bầu cử ĐBQH, Tỉnh/TP,
Xã/Phường, Ghi chú) luôn để trống trong kết quả — vẫn giữ tiêu đề cột khi
xuất Excel (excel_export.py không phụ thuộc các cột này có OCR hay không),
chỉ nội dung hàng bên dưới trống. STT vẫn được OCR RIÊNG bên trong
find_data_row_indices() để lọc hàng dữ liệu — đó là mục đích khác (lọc hàng,
không phải lấy giá trị xuất ra), không bị ảnh hưởng bởi việc bỏ đọc cột STT
để xuất.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from core.ocr_engine import CellOcrResult, OcrEngine
from core.text_cleaning import (
    VALID_ETHNIC_NAMES,
    clean_cccd,
    clean_checkbox,
    clean_date,
    clean_ethnic,
    clean_name,
    clean_text,
    looks_like_clean_address,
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
    (giới hạn trong biên ảnh). LUÔN trả về vùng có ít nhất 1x1 pixel — toạ độ
    đầu vào bất thường (VD từ 1 giả thuyết căn chỉnh cột bị lỗi hình học ở
    trang scan lệch nặng) có thể khiến y1>=y2 hoặc x1>=x2 sau khi giới hạn
    biên, tạo ra mảng RỖNG — cv2.cvtColor() sau đó sẽ crash với lỗi
    "!_src.empty()" nếu nhận mảng rỗng (đã xác nhận thực tế, làm dừng cả
    chương trình giữa chừng dù đã lưu checkpoint các trang trước đó).
    """
    h, w = img_np.shape[:2]
    y1 = max(0, min(y1 - pad, h - 1))
    y2 = max(y1 + 1, min(y2 + pad, h))
    x1 = max(0, min(x1 - pad, w - 1))
    x2 = max(x1 + 1, min(x2 + pad, w))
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

_STT_LABEL_NORM = "STT"
# Khớp CHÍNH XÁC "STT" (trước đây) từng bỏ sót trường hợp OCR đọc nhầm
# "STT" -> "SIT" (2 chữ T dính nhau trong bản scan trông giống chữ I) — xác
# nhận thực tế trên khuvuc16.pdf trang 13: TOÀN BỘ 6 ứng viên cột đều đọc
# "STT" thành "SIT", khiến col0_has_stt luôn False dù ứng viên hình học đúng
# nằm trong số đó, choose_column_alignment() rơi vào nhánh fallback
# "KHONG_xacthuc_duoc" và trả về ứng viên ĐẦU TIÊN chưa kiểm chứng (lệch 1
# cột) — gây lệch cột toàn trang. Dùng khớp mờ như cột "Họ và tên".
_STT_LABEL_FUZZY_CUTOFF = 0.6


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
    hàng đầu trang (header luôn nằm đó) theo từng giả thuyết: cột 0 phải khớp
    MỜ (difflib) với "STT", cột 1 phải khớp MỜ với "Họ và tên" — khớp mờ để
    chịu được OCR đọc lệch (VD "STT" -> "SIT").

    LUÔN xác thực bằng OCR, kể cả khi chỉ có 1 giả thuyết duy nhất — đếm đủ
    số đường kẻ KHÔNG đồng nghĩa vị trí đúng. Nếu không giả thuyết nào khớp
    (VD trang không có header): dùng giả thuyết khớp hình học tốt nhất làm dự
    phòng, đánh dấu rõ trong nhãn để biết đây là kết quả CHƯA xác thực được.
    """
    if not candidates:
        return [], "no-candidates"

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

        col0_has_stt = any(
            difflib.SequenceMatcher(None, _normalize_for_match(r.text), _STT_LABEL_NORM).ratio()
            >= _STT_LABEL_FUZZY_CUTOFF
            for r in col0_results
        )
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


# ---- Checkbox: Nam, Nữ (ĐBQH/Tỉnh/Xã không còn OCR — xem docstring đầu file) ----
_CLAHE_CHECKBOX = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(2, 2))


def _checkbox_variants(cell_bgr: np.ndarray) -> list[np.ndarray]:
    """
    Tạo 2 biến thể ảnh (CLAHE, đảo Otsu) từ 1 ô checkbox đã scale 4x — giảm
    từ 4 xuống 2 biến thể (tối ưu thời gian, chỉ còn OCR 2 cột Nam/Nữ nên
    giảm khối lượng ảnh tương ứng). Giữ lại 2 biến thể bổ trợ nhau nhất:
    CLAHE (tăng tương phản, bắt dấu X mờ/nhạt) và đảo Otsu (nhị phân hoá rõ
    nét, bắt dấu X đậm) — bỏ Otsu thường và ảnh gốc scale (ít bổ sung thông
    tin hơn so với 2 biến thể giữ lại).
    """
    scaled = cv2.resize(cell_bgr, (cell_bgr.shape[1] * 4, cell_bgr.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    gray_clahe = _CLAHE_CHECKBOX.apply(gray)
    _, gray_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    gray_inv = cv2.bitwise_not(gray_otsu)
    return [gray_clahe, gray_inv]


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
    return bool((ink_pixels / gray.size) < ink_ratio_threshold)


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


def read_multiline_vietnamese_columns(
    engine: OcrEngine,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    row_indices: list[int],
    col_specs: list[tuple[int, int, int]],
) -> list[list[CellOcrResult]]:
    """
    Như read_multiline_vietnamese_column(), nhưng OCR NHIỀU cột multiline
    tiếng Việt cùng lúc bằng ĐÚNG 1 lệnh batch_detect_lines() + 1 lệnh
    batch_read_vietnamese() (thay vì 1 cặp lệnh riêng mỗi cột) — dùng cho Tên
    + 3 cột địa chỉ (Thường trú/Tạm trú/Nơi ở hiện tại), giảm số lần gọi
    model nặng nhất trong pipeline so với gọi riêng từng cột.

    col_specs: list (x1, x2, pad) mỗi cột. Trả về list theo thứ tự col_specs,
    mỗi phần tử là list[CellOcrResult] theo thứ tự row_indices.
    """
    crops_rgb_per_col: list[list[np.ndarray]] = [
        [_crop(img_np_rgb, row_boundaries[i], row_boundaries[i + 1], x1, x2, pad=pad) for i in row_indices]
        for (x1, x2, pad) in col_specs
    ]
    n_cols = len(col_specs)
    n_rows = len(row_indices)

    if engine.viet_predictor is None:
        # VietOCR không khởi động được — fallback sang EasyOCR thường trên
        # nguyên cả ô, theo từng cột (tách dòng chỉ có ý nghĩa khi ghép VietOCR).
        return [
            engine.batch_read_generic([_to_bgr(c) for c in crops_rgb], allowlist=None)
            for crops_rgb in crops_rgb_per_col
        ]

    # Gộp toàn bộ ô của mọi cột thành 1 batch detect_lines duy nhất — LỌC BỎ
    # ô trống TRƯỚC khi đưa vào detect (so khớp pixel rẻ, không cần OCR),
    # thay vì để detect_lines() xử lý xong mới phát hiện ô đó trống. 1 cử tri
    # thường chỉ có dữ liệu ở ĐÚNG 1 trong 3 cột địa chỉ (Thường trú/Tạm trú/
    # Nơi ở hiện tại — xem docstring đầu file), 2 cột còn lại chắc chắn trống
    # — lọc trước giảm đáng kể khối lượng đưa vào detect_lines() (bước tốn
    # thời gian nhất trong 2 bước gộp ở đây).
    all_crops_bgr: list[np.ndarray] = []
    cell_owner: list[tuple[int, int]] = []  # (chỉ số cột trong col_specs, chỉ số hàng trong row_indices)
    for col_idx, crops_rgb in enumerate(crops_rgb_per_col):
        for row_pos in range(n_rows):
            cell_rgb = crops_rgb[row_pos]
            if _is_blank_cell(cell_rgb):
                continue  # ô trống thật — để rỗng, KHÔNG tốn công detect/OCR
            all_crops_bgr.append(_to_bgr(cell_rgb))
            cell_owner.append((col_idx, row_pos))

    boxes_per_cell = engine.batch_detect_lines(all_crops_bgr) if all_crops_bgr else []

    line_images: list[Image.Image] = []
    line_owner: list[tuple[int, int]] = []  # (chỉ số cột, chỉ số hàng)
    for (col_idx, row_pos), boxes in zip(cell_owner, boxes_per_cell):
        cell_rgb = crops_rgb_per_col[col_idx][row_pos]
        cell_h = cell_rgb.shape[0]
        lines = _group_boxes_into_lines(boxes, cell_h)
        if not lines:
            # Đã lọc ô trống thật ở trên — tới đây nghĩa là ô CÓ mực nhưng
            # detect() không tách được thành dòng riêng (VD chỉ 1 cụm ngắn) —
            # dùng nguyên cả ô làm 1 dòng, không bỏ qua.
            line_images.append(Image.fromarray(cell_rgb))
            line_owner.append((col_idx, row_pos))
            continue
        for (lx1, lx2, ly1, ly2) in lines:
            line_crop = _crop(cell_rgb, ly1, ly2, lx1, lx2, pad=2)
            if line_crop.size == 0:
                continue
            if _is_blank_cell(line_crop):
                continue  # detect() bắt nhầm viền bảng/vệt mực nhạt thành "1 dòng chữ"
            line_images.append(Image.fromarray(line_crop))
            line_owner.append((col_idx, row_pos))

    # Gộp toàn bộ dòng của MỌI cột thành 1 batch VietOCR duy nhất.
    line_results = engine.batch_read_vietnamese(line_images)

    per_cell_texts: dict[tuple[int, int], list[str]] = defaultdict(list)
    per_cell_confs: dict[tuple[int, int], list[float]] = defaultdict(list)
    for owner, result in zip(line_owner, line_results):
        per_cell_texts[owner].append(result.text)
        per_cell_confs[owner].append(result.confidence)

    results_per_col: list[list[CellOcrResult]] = []
    for col_idx in range(n_cols):
        col_results: list[CellOcrResult] = []
        for row_pos in range(n_rows):
            key = (col_idx, row_pos)
            texts = per_cell_texts.get(key, [])
            confs = per_cell_confs.get(key, [])
            if not texts:
                col_results.append(CellOcrResult(text="", confidence=0.0))
            else:
                col_results.append(CellOcrResult(text=" ".join(t for t in texts if t), confidence=min(confs)))
        results_per_col.append(col_results)
    return results_per_col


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
def _empty_cells(n: int) -> list[CellOcrResult]:
    """
    Trả về n ô rỗng — dùng cho các cột KHÔNG còn OCR (STT, Tạm trú, Nơi ở
    hiện tại, Bầu cử ĐBQH, Tỉnh/TP, Xã/Phường, Ghi chú — xem docstring đầu
    file). confidence=1.0 vì đây là "trống có chủ đích" (không OCR), không
    phải OCR đọc ra rỗng — không nên bị coi là đáng ngờ.
    """
    return [CellOcrResult(text="", confidence=1.0) for _ in range(n)]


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


# Confidence luôn gán cho ô Nam/Nữ được ĐOÁN (không phải OCR thật) — cố ý đặt
# dưới CONFIDENCE_THRESHOLD (core/confidence.py) để luôn bị tô vàng, bắt buộc
# người xem cuối cùng tự kiểm tra lại, không coi là dữ liệu chắc chắn đúng.
_GENDER_GUESS_CONFIDENCE = 0.0


def _guess_gender_if_missing(
    name: list[CellOcrResult], nam: list[CellOcrResult], nu: list[CellOcrResult]
) -> tuple[list[CellOcrResult], list[CellOcrResult]]:
    """
    Khi CẢ Nam và Nữ đều trống ở 1 hàng dữ liệu (bất thường — 1 cử tri thật
    luôn có đúng 1 trong 2 được đánh dấu, nhiều khả năng OCR đọc trượt dấu X
    mờ/nhạt): đoán giới tính theo từ đệm trong tên, DÙNG LẠI đúng bộ marker
    của _resolve_gender_conflict ("THỊ" → nữ, các từ đệm nam phổ biến → nam,
    mặc định Nam nếu không xác định được), điền X vào ô đoán được.

    Đây LÀ 1 ngoại lệ có chủ đích với nguyên tắc "không tự đoán dữ liệu" —
    theo yêu cầu người dùng, đổi lại LUÔN gán confidence thấp
    (_GENDER_GUESS_CONFIDENCE) cho ô vừa đoán để bị tô vàng, không bao giờ
    coi là kết quả chắc chắn.
    """
    new_nam = list(nam)
    new_nu = list(nu)
    for i in range(len(name)):
        if new_nam[i].text or new_nu[i].text:
            continue  # đã có ít nhất 1 bên được đánh dấu — không cần đoán
        tokens = name[i].text.upper().split()
        is_female = any(t in _FEMALE_MARKERS for t in tokens)
        is_male = any(t in _MALE_MARKERS for t in tokens)
        if is_female and not is_male:
            new_nu[i] = CellOcrResult(text="X", confidence=_GENDER_GUESS_CONFIDENCE)
        else:
            new_nam[i] = CellOcrResult(text="X", confidence=_GENDER_GUESS_CONFIDENCE)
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


# ---- Quy tắc cấu trúc độc lập với confidence OCR (CCCD/ngày sinh/dân tộc/
# địa chỉ) — confidence OCR chỉ đo độ rõ nét khi đọc KÝ TỰ, không biết kết
# quả cuối có đúng CẤU TRÚC mong đợi hay không (VD OCR đọc rất rõ nhưng lại
# thiếu 1 số CCCD do lỗi detect box — confidence vẫn cao dù kết quả sai). Các
# hàm dưới đây ép confidence xuống dưới CONFIDENCE_THRESHOLD (core/confidence.py)
# khi phát hiện vi phạm cấu trúc, để chắc chắn bị tô vàng bất kể OCR tự báo
# cáo confidence gì — không đoán/sửa nội dung, chỉ đánh dấu để người xem tự
# kiểm tra (đúng nguyên tắc "tin cậy thay vì đoán mù").
_RULE_VIOLATION_CONFIDENCE = 0.0

_CCCD_VALID_LENGTH = 12


def _flag_invalid_cccd_length(cell: CellOcrResult) -> CellOcrResult:
    """CCCD thật luôn đủ 12 ký tự — khác đi (thường do OCR làm rớt/thừa 1 số)
    tô vàng bất kể confidence gốc. Ô rỗng không bị đánh dấu (rỗng có thể hợp
    lệ, xử lý riêng ở nơi khác)."""
    if cell.text and len(cell.text) != _CCCD_VALID_LENGTH:
        return CellOcrResult(text=cell.text, confidence=min(cell.confidence, _RULE_VIOLATION_CONFIDENCE))
    return cell


_DATE_FORMAT_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def _flag_invalid_date_format(cell: CellOcrResult) -> CellOcrResult:
    """Ngày sinh phải đúng dạng dd/mm/yyyy (VD 02/08/2003): đúng hình dạng 2
    số/2 số/4 số VÀ ngày 1-31, tháng 1-12 hợp lệ — sai dạng hoặc ngày/tháng
    vô lý (VD "99/99/2003") tô vàng bất kể confidence gốc."""
    if not cell.text:
        return cell
    m = _DATE_FORMAT_RE.match(cell.text)
    valid = bool(m) and 1 <= int(m.group(1)) <= 31 and 1 <= int(m.group(2)) <= 12
    if not valid:
        return CellOcrResult(text=cell.text, confidence=min(cell.confidence, _RULE_VIOLATION_CONFIDENCE))
    return cell


def _flag_invalid_ethnic(cell: CellOcrResult) -> CellOcrResult:
    """Dân tộc phải khớp đúng 1 tên hợp lệ đã biết (VALID_ETHNIC_NAMES,
    text_cleaning.py) — không khớp (rác OCR không fuzzy-match được) tô vàng
    bất kể confidence gốc."""
    if cell.text and cell.text not in VALID_ETHNIC_NAMES:
        return CellOcrResult(text=cell.text, confidence=min(cell.confidence, _RULE_VIOLATION_CONFIDENCE))
    return cell


def _flag_if_still_has_garbage(cleaned: list[CellOcrResult]) -> list[CellOcrResult]:
    """
    Tô vàng CHỈ KHI sau khi qua clean_text() mà kết quả vẫn còn dấu hiệu rác
    ở đầu chuỗi (không bắt đầu đúng bằng Số nhà/Tổ/Ấp/KP/Khu phố — xem
    text_cleaning.looks_like_clean_address()) — KHÔNG tô chỉ vì có cắt bớt gì
    đó. Cắt sạch hoàn toàn (trường hợp phổ biến nhất trong dữ liệu thực tế)
    không đáng cảnh báo; tô tràn lan mọi hàng có cắt rác (kể cả cắt đúng)
    từng khiến độ tin cậy trung bình mỗi trang tụt còn 2-5% dù dữ liệu thực
    tế đúng gần hết, gây hiểu nhầm nghiêm trọng cho người xem về chất lượng
    file — đã xác nhận thực tế và đổi lại theo hướng này.
    """
    result = []
    for c in cleaned:
        if c.text and not looks_like_clean_address(c.text):
            result.append(CellOcrResult(text=c.text, confidence=min(c.confidence, _RULE_VIOLATION_CONFIDENCE)))
        else:
            result.append(c)
    return result


def read_page(
    engine: OcrEngine,
    img_pil,
    row_boundaries: list[int],
    col_boundaries: list[int],
    region: dict | None = None,
) -> list[RowCells]:
    """
    Đọc 9 cột quan trọng (Tên, Ngày sinh, Nam, Nữ, CCCD, Dân tộc, Thường trú,
    Tạm trú, Nơi ở hiện tại) cho 1 trang, lọc ra các hàng dữ liệu thật rồi
    trả về list[RowCells] đủ 14 cột (5 cột còn lại luôn trống — xem docstring
    đầu file). region: dict đã load qua region_config.load_region() — nếu
    có, hoàn thiện địa danh cắt cụt trong cả 3 cột địa chỉ.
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
        """Gọi callback on_column (nếu có) báo vừa OCR xong 1 cột."""
        if on_column is not None:
            on_column(label)

    n = len(row_indices)
    # STT không còn OCR để xuất — renumber_stt() trong excel_export.py ghi đè
    # 1..N cho mọi hàng ngay trước khi xuất, giá trị OCR ở đây không bao giờ
    # được dùng tới. STT vẫn được OCR RIÊNG bên trong find_data_row_indices()
    # để lọc hàng dữ liệu — mục đích khác, không bị ảnh hưởng.
    stt = _empty_cells(n)

    # Tên + Thường trú + Tạm trú + Nơi ở hiện tại: 4 cột multiline tiếng Việt
    # còn OCR, gộp thành 1 lần detect + 1 batch VietOCR duy nhất (xem
    # read_multiline_vietnamese_columns) — Tạm trú/Nơi ở hiện tại thêm lại
    # theo yêu cầu (cử tri chỉ khai tạm trú/nơi ở hiện tại, không có Thường
    # trú, sẽ mất địa chỉ hoàn toàn nếu bỏ OCR 2 cột này).
    name, thuong_tru, tam_tru, hien_tai = read_multiline_vietnamese_columns(
        engine,
        img_np_rgb,
        row_boundaries,
        row_indices,
        [
            (col_boundaries[1], col_boundaries[2], 6),  # Tên
            (col_boundaries[7], col_boundaries[8], 12),  # Thường trú
            (col_boundaries[8], col_boundaries[9], 12),  # Tạm trú
            (col_boundaries[9], col_boundaries[10], 12),  # Nơi ở hiện tại
        ],
    )
    _mark("Tên + Thường trú + Tạm trú + Nơi ở hiện tại")

    date = read_date_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("Ngày sinh")
    cccd = read_cccd_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("CCCD")
    ethnic = read_ethnic_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _mark("Dân tộc")

    # Chỉ còn 2 cột checkbox (Nam, Nữ) — ĐBQH/Tỉnh/Xã không còn OCR, xem
    # docstring đầu file. Gộp Nam+Nữ thành 1 lệnh batch OCR duy nhất.
    nam, nu = read_checkbox_columns(
        engine,
        img_np_rgb,
        row_boundaries,
        row_indices,
        [
            (col_boundaries[3], col_boundaries[4]),
            (col_boundaries[4], col_boundaries[5]),
        ],
    )
    _mark("Checkbox (Nam/Nữ)")

    # Bầu cử ĐBQH, Tỉnh/TP, Xã/Phường, Ghi chú: không còn OCR (tối ưu thời
    # gian, theo yêu cầu) — vẫn giữ cột trong Excel, luôn để trống nội dung.
    dbqh = _empty_cells(n)
    tinh = _empty_cells(n)
    xa = _empty_cells(n)
    ghi_chu = _empty_cells(n)

    # ---- Cleaning tổng quát (text_cleaning.py) — không đụng địa danh ----
    name = _apply_clean(name, _clean_name_vietocr)
    date = _apply_clean(date, clean_date)
    date = [_flag_suspicious_date(c) for c in date]
    date = [_flag_invalid_date_format(c) for c in date]
    nam = _apply_clean(nam, clean_checkbox)
    nu = _apply_clean(nu, clean_checkbox)
    nam, nu = _resolve_gender_conflict(name, nam, nu)
    nam, nu = _guess_gender_if_missing(name, nam, nu)
    cccd = _apply_clean(cccd, lambda t: normalize_cccd_pattern(clean_cccd(t)))
    cccd = [_flag_invalid_cccd_length(c) for c in cccd]
    ethnic = _apply_clean(ethnic, clean_ethnic)
    ethnic = [_flag_invalid_ethnic(c) for c in ethnic]
    # Địa chỉ: cleanup tổng quát trước (xoá rác đầu chuỗi), sau đó hoàn thiện
    # địa danh theo region config nếu có (Tỉnh/Phường) — KP/Ấp phức tạp để lại
    # cho address_cluster.py.
    thuong_tru = _apply_clean(thuong_tru, clean_text)
    thuong_tru = _flag_if_still_has_garbage(thuong_tru)

    tam_tru = _apply_clean(tam_tru, clean_text)
    tam_tru = _flag_if_still_has_garbage(tam_tru)

    hien_tai = _apply_clean(hien_tai, clean_text)
    hien_tai = _flag_if_still_has_garbage(hien_tai)

    if region is not None:
        from core.region_config import complete_address

        thuong_tru = _apply_clean(thuong_tru, lambda t: complete_address(t, region))
        tam_tru = _apply_clean(tam_tru, lambda t: complete_address(t, region))
        hien_tai = _apply_clean(hien_tai, lambda t: complete_address(t, region))

    rows: list[RowCells] = []
    for i in range(len(row_indices)):
        cells = [
            stt[i], name[i], date[i], nam[i], nu[i], cccd[i], ethnic[i],
            thuong_tru[i], tam_tru[i], hien_tai[i], dbqh[i], tinh[i], xa[i], ghi_chu[i],
        ]
        rows.append(RowCells(cells=cells))
    return rows
