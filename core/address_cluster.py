"""Gộp các biến thể OCR của cùng một địa chỉ thật bằng fuzzy matching, sau
khi đã OCR toàn bộ PDF. Thuật toán TỔNG QUÁT — dựa trên cấu trúc địa chỉ
(số nhà, số Tổ, loại KP/Ấp, tiền tố đặc biệt), không hard-code tên địa danh
— khác với region_config.complete_address() (chỉ hoàn thiện Tỉnh/Phường bị
cắt cụt cuối chuỗi). Hai module giải quyết 2 vấn đề khác nhau:
  - region_config.complete_address(): "...Tỉnh" → "...Tỉnh Đồng Nai" (thiếu)
  - address_cluster (module này): 3 cách viết khác nhau của CÙNG 1 địa chỉ
    thật (do OCR mỗi lần đọc lệch chút ít) → gộp về 1 dạng chuẩn duy nhất.

Port nguyên thuật toán từ ConvertTool.py gốc (build_address_clusters,
apply_address_clusters) — đã kiểm chứng đúng qua sản xuất thực tế, không
đổi logic, chỉ đổi kiểu dữ liệu đầu vào cho khớp result_store.py (list[list[dict]]
thay vì list[list[str]]).
"""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from typing import Any

from core.text_cleaning import _viet_base

# Cột địa chỉ trong RowCells/result_store (0-based): Thường trú, Tạm trú, Nơi ở hiện tại
_ADDR_COL_INDICES = (7, 8, 9)

_ADDR_SPECIAL_PREFIX_RE = re.compile(
    r"^(Ch[uù][aà]|Nh[aà]\s+tr[oọ]|Ph[oò]ng\s+tr[oọ]|Mi[eế]u|Đ[iì]nh\b)",
    re.IGNORECASE,
)


def _extract_to_num(text: str) -> str:
    """Trích số Tổ từ địa chỉ. VD: 'Tổ 5, KP...' → '5'. Trả '' nếu không có."""
    m = re.search(r"\bT[ổỔ]\s*(\d+)", text, re.IGNORECASE)
    return m.group(1) if m else ""


def _norm_addr(s: str) -> str:
    """Chuẩn hoá địa chỉ về dạng không dấu để so sánh."""
    return re.sub(r"\s+", " ", _viet_base(s)).strip().upper()


_WARD_PROVINCE_MARKER_RE = re.compile(r"\b(?:PHUONG|XA|TINH)\b")


def _addr_core(norm_addr: str) -> str:
    """Phần "lõi" địa chỉ (số nhà, Tổ, KP/Ấp...) dùng để so khớp mờ khi
    cluster — cắt bỏ đoạn Phường/Xã/Tỉnh trở về sau.

    Trong 1 lần chạy, mọi địa chỉ đều thuộc CÙNG 1 khu vực nên đoạn này lẽ ra
    luôn giống hệt nhau, không giúp phân biệt 2 địa chỉ thật khác nhau. Nếu
    OCR đọc SÓT HẲN đoạn này ở 1 vài dòng (khác với bị cắt cụt ở cuối — case
    đó region_config.complete_address() đã xử lý), giữ nó lại trong phép so
    khớp sẽ làm giảm oan độ tương đồng giữa 2 địa chỉ thực chất là một (đã
    xác nhận thực tế: "...KP Bửu Hòa 3, Tỉnh Đồng Nai" so với "...KP Bửu Hòa
    3, Phường Biên Hòa, Tỉnh Đồng Nai" — cùng 1 địa chỉ nhưng ratio tụt dưới
    ngưỡng chỉ vì thiếu cụm "Phường Biên Hòa,")."""
    m = _WARD_PROVINCE_MARKER_RE.search(norm_addr)
    return norm_addr[: m.start()].strip() if m else norm_addr


def _extract_house_num(text: str) -> str:
    """Trích số nhà ở đầu địa chỉ. VD: 'Số nhà 92, Tổ 10...' → '92', 'K2/13H,
    Kp3...' → 'K2/13H' (cho phép 1 chữ cái đứng trước số, VD "K" trong "Khu").
    '' nếu không có."""
    t = text.strip()
    t = re.sub(r"^S[Ôố]\s*(?:nh[àa])?\s*", "", t, flags=re.IGNORECASE)
    m = re.match(r"^([A-Za-z]?\d[A-Za-z0-9/]*)", t)
    return m.group(1) if m else ""


def _addr_special_prefix(text: str) -> str:
    """Trả keyword đặc biệt đầu địa chỉ (Chùa, Nhà trọ...) — ngăn cluster nhầm
    địa chỉ đặc biệt với địa chỉ thông thường dù text gần giống nhau."""
    m = _ADDR_SPECIAL_PREFIX_RE.match(text.strip())
    return _viet_base(m.group(1)).upper() if m else ""


def _addr_admin_type(text: str) -> str:
    """Trả 'AP' nếu có 'Ấp', 'KP' nếu có 'KP'/'Khu phố', '' nếu không rõ.

    Dùng lookahead thay vì \\b ở cuối "KP"/"AP" — "Kp3" (viết liền, không cách
    trước số) không có ranh giới từ giữa "P" và "3" (cả 2 đều là ký tự
    chữ/số), nên \\bKP\\b sẽ KHÔNG khớp dù "Kp3" và "KP 3" cùng nghĩa."""
    b = _viet_base(text).upper()
    if re.search(r"\bAP(?![A-Z])", b):
        return "AP"
    if re.search(r"\bKP(?![A-Z])", b):
        return "KP"
    return ""


def _extract_admin_unit_num(text: str) -> str:
    """Trích số thứ tự KP/Ấp. Chỉ khớp khi tên đơn vị kết thúc bằng số, VD
    'KP 3' hoặc 'Kp3'. VD 'KP Bửu Hòa 3' → khớp '3' (số ở cuối trước dấu
    phẩy/hết chuỗi)."""
    b = _viet_base(text).upper()
    m = re.search(r"\b(?:KP|AP)(?![A-Z])[^,]*?(\d+)(?:\s*,|\s*$)", b)
    return m.group(1) if m else ""


# GIỚI HẠN ĐÃ BIẾT (xác nhận qua dữ liệu thật, chưa xử lý — không phải bug
# mới, có sẵn từ thuật toán gốc): nếu địa chỉ của 2 người KHÁC NHAU đều bị
# rác bleed từ cột kế bên (Tên/CCCD) ở đầu chuỗi, và phần rác đó TRÙNG NHAU
# CHÍNH XÁC (VD cả 2 cùng bắt đầu "0019 ..."), guard số nhà có thể bị đánh
# lừa ghép nhầm — vì _extract_house_num trích nhầm phần rác làm "số nhà".
# Đã chặn được trường hợp phổ biến hơn (rác đầu rỗng/không match số ở đầu),
# trường hợp còn lại hiếm hơn (cần trùng ký tự rác chính xác). Gốc rễ thật
# sự là địa chỉ chưa được strip rác bleed (thuộc phần clean_address phức
# tạp của bản gốc, cố tình chưa port — xem text_cleaning.py). Cần dữ liệu
# thật nhiều hơn để thiết kế đúng heuristic strip rác trước khi sửa tận gốc.
def build_address_clusters(
    rows: list[list[dict[str, Any]]],
    col_indices: tuple = _ADDR_COL_INDICES,
    threshold: float = 0.82,
) -> dict[str, str]:
    """Greedy fuzzy cluster địa chỉ trên toàn bộ dữ liệu đã OCR. Canonical =
    dạng xuất hiện NHIỀU NHẤT trong cluster. Trả về dict: norm(addr) → canonical.

    4 guard chặn merge nhầm (giữ nguyên từ bản gốc):
    1. Số nhà phải giống nhau
    2. Ấp và KP không bao giờ merge với nhau
    3. Số thứ tự KP/Ấp phải giống nhau (KP 1 ≠ KP 3)
    4. Địa chỉ đặc biệt (Chùa, Nhà trọ...) không merge với địa chỉ thường
    """
    addresses = []
    for row in rows:
        for ci in col_indices:
            if ci < len(row) and row[ci]["text"].strip():
                addresses.append(row[ci]["text"].strip())

    if not addresses:
        return {}

    by_to: dict[str, list[str]] = defaultdict(list)
    for addr in addresses:
        by_to[_extract_to_num(addr)].append(addr)

    cluster_map: dict[str, str] = {}

    for _to_num, group in by_to.items():
        clusters: list[dict[str, Any]] = []

        for addr in group:
            norm_addr = _norm_addr(addr)
            core_addr = _addr_core(norm_addr)
            hn_addr = _extract_house_num(addr)
            at_addr = _addr_admin_type(addr)
            au_addr = _extract_admin_unit_num(addr)
            sp_addr = _addr_special_prefix(addr)
            best_cluster = None
            best_ratio = 0.0

            for cl in clusters:
                # GUARD 1: số nhà phải giống nhau. Nếu CẢ HAI đều rỗng (không
                # trích được số nhà — VD rác đầu chuỗi che mất) thì KHÔNG đủ
                # thông tin để merge an toàn, chặn luôn thay vì cho qua (đã
                # xác nhận thực nghiệm: 2 địa chỉ rỗng số nhà cả 2 bên có thể
                # là 2 người hoàn toàn khác nhau, merge nhầm là lỗi PII).
                if not hn_addr and not cl["house_num"]:
                    continue
                if hn_addr != cl["house_num"]:
                    continue
                if at_addr and cl["admin_type"] and at_addr != cl["admin_type"]:
                    continue
                if au_addr and cl["admin_unit_num"] and au_addr != cl["admin_unit_num"]:
                    continue
                if sp_addr != cl.get("special_prefix", ""):
                    continue
                ratio = difflib.SequenceMatcher(None, core_addr, cl["repr_core"]).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_cluster = cl

            if best_cluster and best_ratio >= threshold:
                best_cluster["members"].append(addr)
            else:
                clusters.append(
                    {
                        "repr_norm": norm_addr,
                        "repr_core": core_addr,
                        "house_num": hn_addr,
                        "admin_type": at_addr,
                        "admin_unit_num": au_addr,
                        "special_prefix": sp_addr,
                        "members": [addr],
                    }
                )

        for cl in clusters:
            counter = Counter(cl["members"])
            canonical = counter.most_common(1)[0][0]
            for member in cl["members"]:
                cluster_map[_norm_addr(member)] = canonical

    return cluster_map


def apply_address_clusters(text: str, cluster_map: dict[str, str], threshold: float = 0.82) -> str:
    """Map 1 địa chỉ OCR về canonical form: exact match trước, fuzzy match sau."""
    if not text or not cluster_map:
        return text

    norm = _norm_addr(text)
    if norm in cluster_map:
        return cluster_map[norm]
    core = _addr_core(norm)

    to_num = _extract_to_num(text)
    hn_text = _extract_house_num(text)
    at_text = _addr_admin_type(text)
    au_text = _extract_admin_unit_num(text)
    sp_text = _addr_special_prefix(text)
    best_key = None
    best_ratio = 0.0

    for key, canonical in cluster_map.items():
        if to_num and _extract_to_num(canonical) != to_num:
            continue
        can_hn = _extract_house_num(canonical)
        if not hn_text and not can_hn:
            continue  # cả 2 rỗng số nhà — không đủ thông tin để gán an toàn
        if hn_text != can_hn:
            continue
        can_at = _addr_admin_type(canonical)
        if at_text and can_at and at_text != can_at:
            continue
        can_au = _extract_admin_unit_num(canonical)
        if au_text and can_au and au_text != can_au:
            continue
        if sp_text != _addr_special_prefix(canonical):
            continue
        ratio = difflib.SequenceMatcher(None, core, _addr_core(key)).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_key = key

    if best_ratio >= threshold and best_key:
        return cluster_map[best_key]

    return text


def cluster_rows(
    rows: list[list[dict[str, Any]]],
    col_indices: tuple = _ADDR_COL_INDICES,
    threshold: float = 0.82,
) -> dict[str, str]:
    """Build cluster map rồi áp dụng lên TẤT CẢ hàng, sửa tại chỗ (in-place)
    text của các ô địa chỉ. Trả về cluster_map (để log/debug nếu cần)."""
    cluster_map = build_address_clusters(rows, col_indices, threshold)
    if not cluster_map:
        return cluster_map

    for row in rows:
        for ci in col_indices:
            if ci < len(row) and row[ci]["text"].strip():
                row[ci]["text"] = apply_address_clusters(row[ci]["text"], cluster_map, threshold)

    return cluster_map
