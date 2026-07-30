"""Đọc/ghi/validate file cấu hình khu vực (regions/*.yaml) — dùng chung bởi
CLI và web (Giai đoạn 5, chưa xây). Đây là module DUY NHẤT chịu trách nhiệm
ghi file YAML — cả CLI lẫn form web đều gọi qua đây để đảm bảo luôn tạo ra
cùng 1 cấu trúc/schema, không lệch nhau.

Schema 1 file region:
    name: dong_nai_bien_hoa       # định danh, khớp tên file (không đuôi)
    province: "Đồng Nai"
    ward_type: "Phường"           # "Phường" hoặc "Xã"
    ward: "Biên Hòa"
    sub_units:                    # KP/Ấp trong khu vực (tuỳ chọn)
      - type: "KP"
        name: "Bửu Hòa 3"

Cũng chứa complete_address() — hoàn thiện địa chỉ bị OCR cắt cụt (VD "Tỉnh$"
hoặc "Tỉnh Nai" thiếu từ giữa) DỰA TRÊN CONFIG, không hard-code tên địa danh
trong code — đúng nguyên tắc đã thống nhất (Nguyên tắc 02 trong artifact).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

REGIONS_DIR = Path(__file__).resolve().parent.parent / "regions"

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def list_regions() -> list[str]:
    """Quét regions/, trả về danh sách tên khu vực (không đuôi .yaml)."""
    if not REGIONS_DIR.exists():
        return []
    return sorted(p.stem for p in REGIONS_DIR.glob("*.yaml"))


def _region_path(name: str) -> Path:
    """Đường dẫn file regions/<name>.yaml."""
    return REGIONS_DIR / f"{name}.yaml"


def load_region(name: str) -> dict[str, Any]:
    """Đọc regions/<name>.yaml. Raise FileNotFoundError nếu chưa tồn tại —
    KHÔNG tự đoán/dùng tạm config khu vực khác (đúng bài học từ hiện trạng
    hard-code cũ: im lặng chèn sai địa danh)."""
    path = _region_path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có config cho khu vực '{name}' ({path}). "
            f"Các khu vực đã có: {list_regions() or '(chưa có khu vực nào)'}"
        )
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def validate_region(name: str, data: dict[str, Any]) -> None:
    """Raise ValueError với lý do cụ thể nếu dữ liệu không hợp lệ."""
    if not _NAME_PATTERN.match(name):
        raise ValueError(
            f"Tên khu vực '{name}' không hợp lệ — chỉ gồm chữ thường, số, gạch dưới, "
            f"bắt đầu bằng chữ cái (VD: dong_nai_bien_hoa)."
        )
    for field in ("province", "ward"):
        if not str(data.get(field, "")).strip():
            raise ValueError(f"Thiếu trường bắt buộc '{field}' (không được rỗng).")
    ward_type = data.get("ward_type", "Phường")
    if ward_type not in ("Phường", "Xã", "Đặc khu"):
        raise ValueError(f"ward_type '{ward_type}' không hợp lệ — phải là 'Phường', 'Xã' hoặc 'Đặc khu'.")
    for su in data.get("sub_units", []) or []:
        if not su.get("type") or not su.get("name"):
            raise ValueError(f"sub_unit không hợp lệ (thiếu type/name): {su}")


def save_region(name: str, data: dict[str, Any]) -> Path:
    """Validate rồi ghi regions/<name>.yaml. Trả về đường dẫn đã ghi."""
    validate_region(name, data)
    REGIONS_DIR.mkdir(exist_ok=True)
    payload = {
        "name": name,
        "province": data["province"].strip(),
        "ward_type": data.get("ward_type", "Phường"),
        "ward": data["ward"].strip(),
        "sub_units": data.get("sub_units", []) or [],
    }
    path = _region_path(name)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    return path


def delete_region(name: str) -> None:
    """Xoá regions/<name>.yaml. Raise FileNotFoundError nếu chưa tồn tại."""
    path = _region_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Khu vực '{name}' không tồn tại ({path}).")
    path.unlink()


# ---------------------------------------------------------------------------
# Hoàn thiện địa chỉ bị OCR cắt cụt — dựa trên config, không hard-code
# ---------------------------------------------------------------------------


def complete_address(text: str, region: dict[str, Any]) -> str:
    """Hoàn thiện địa chỉ bị cắt cụt ở cuối chuỗi dựa trên config khu vực.

    Xử lý 2 dạng quan sát được thực tế:
    1. Cắt hoàn toàn: "...Tổ 5, KP Bửu Hòa 3, Phường Biên Hòa, Tỉnh" (mất hẳn
       tên tỉnh) — bổ sung tên tỉnh đầy đủ.
    2. Mất từ giữa: "...Tỉnh Nai" (OCR đọc sót từ "Đồng") — nếu phần đuôi sau
       "Tỉnh" khớp với TỪ CUỐI của tên tỉnh thật trong config, thay bằng tên
       tỉnh đầy đủ.

    KHÔNG xử lý hoàn thiện tên KP/Ấp phức tạp (nhiều biến thể viết tắt) —
    phạm vi đó cần fuzzy-matching sâu hơn, để lại cho address_cluster.py xử
    lý sau OCR toàn bộ (cluster theo biến thể), không lặp lại ở đây.
    """
    if not text:
        return text

    province = region.get("province", "").strip()
    ward = region.get("ward", "").strip()
    ward_type = region.get("ward_type", "Phường")

    if province:
        province_last_word = province.split()[-1]
        # "...Tỉnh" hoặc "...Tỉnh <từ cuối tên tỉnh>" ở cuối chuỗi → thay đầy đủ
        pattern = re.compile(
            rf"\bT[ỉi]nh\b\s*(?:{re.escape(province_last_word)})?\s*$",
            re.IGNORECASE,
        )
        if pattern.search(text):
            text = pattern.sub(f"Tỉnh {province}", text)

    if ward:
        # "...Phường" (hoặc Xã) đứng trơ trọi cuối chuỗi → bổ sung tên + tỉnh
        ward_pattern = re.compile(rf"\b{re.escape(ward_type)}\b\s*$", re.IGNORECASE)
        if ward_pattern.search(text):
            suffix = f"{ward_type} {ward}"
            if province:
                suffix += f", Tỉnh {province}"
            text = ward_pattern.sub(suffix, text)

    return text
