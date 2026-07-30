"""Ước lượng số tiến trình OCR song song AN TOÀN cho máy hiện tại.

Mỗi tiến trình tự nạp riêng 1 bản EasyOCR+VietOCR (~1-2GB RAM) — xem ghi chú
trong main.py về lý do trước đây bỏ multiprocessing (máy yếu, CPU-only, dễ
treo/tràn RAM khi chạy nhiều tiến trình không kiểm soát). Module này KHÔNG tự
động chặn người dùng chạy nhiều tiến trình hơn khuyến nghị — chỉ tính toán và
cảnh báo rõ ràng, để người dùng tự quyết định (không đoán mù, không im lặng
tự hạ mức mà không nói).

Không dùng psutil (không có trong requirements.txt) — tự đọc RAM tổng bằng
API hệ điều hành (POSIX: os.sysconf; Windows: ctypes GlobalMemoryStatusEx).
"""

from __future__ import annotations

import os
import sys

MAX_WORKERS = 4
_RAM_PER_WORKER_GB = 2.5  # ước lượng: model (~1-2GB) + buffer ảnh/OCR mỗi tiến trình
_RESERVED_OS_RAM_GB = 2.0  # chừa lại cho hệ điều hành + tiến trình chính


def get_total_ram_gb() -> float | None:
    """Trả về tổng RAM máy (GB), hoặc None nếu không xác định được (không chặn chạy)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return stat.ullTotalPhys / (1024**3)
        else:
            page_size = os.sysconf("SC_PAGE_SIZE")
            page_count = os.sysconf("SC_PHYS_PAGES")
            return (page_size * page_count) / (1024**3)
    except (ValueError, OSError, AttributeError):
        return None


def _compute_safe_workers() -> tuple[int, int, float | None, list[str]]:
    """
    Tính số tiến trình an toàn tối đa theo CPU/RAM máy hiện tại (không quan
    tâm người dùng muốn chạy bao nhiêu) — dùng chung cho cả
    recommend_safe_workers() (hạ xuống khi người dùng yêu cầu vượt an toàn)
    và auto_select_workers() (tự chọn khi người dùng không chỉ định gì).
    Trả về (safe_workers, cpu_count, total_ram_gb, cảnh báo phát sinh khi tính).
    """
    warnings: list[str] = []
    cpu_count = os.cpu_count() or 1
    total_ram_gb = get_total_ram_gb()

    safe_by_cpu = max(1, cpu_count // 2)  # OCR forward pass nặng CPU — chừa lại core cho hệ thống
    if total_ram_gb is not None:
        usable_ram = max(0.0, total_ram_gb - _RESERVED_OS_RAM_GB)
        safe_by_ram = max(1, int(usable_ram // _RAM_PER_WORKER_GB))
    else:
        safe_by_ram = 1
        warnings.append(
            "Không xác định được tổng RAM máy — giả định máy yếu, chỉ cho phép 1 tiến trình."
        )

    safe_workers = max(1, min(MAX_WORKERS, safe_by_cpu, safe_by_ram))
    return safe_workers, cpu_count, total_ram_gb, warnings


def recommend_safe_workers(requested: int) -> tuple[int, list[str]]:
    """
    So khớp `requested` (số tiến trình người dùng TỰ CHỈ ĐỊNH qua --workers)
    với cấu hình máy hiện tại. Trả về (số tiến trình thực tế nên dùng, list
    cảnh báo để in ra CLI). Không tự tăng số tiến trình lên — chỉ hạ xuống
    khi phát hiện máy không đủ RAM/CPU, và luôn giải thích rõ lý do.
    """
    requested = max(1, min(requested, MAX_WORKERS))
    if requested == 1:
        return 1, []

    safe_workers, cpu_count, total_ram_gb, warnings = _compute_safe_workers()
    safe_workers = min(requested, safe_workers)

    if safe_workers < requested:
        ram_txt = f"{total_ram_gb:.1f}GB" if total_ram_gb is not None else "không xác định"
        warnings.append(
            f"Yêu cầu {requested} tiến trình song song, nhưng máy hiện có {cpu_count} lõi CPU "
            f"và {ram_txt} RAM — mỗi tiến trình OCR cần thêm ~{_RAM_PER_WORKER_GB:.1f}GB RAM "
            f"(model EasyOCR+VietOCR), chạy quá số an toàn dễ gây treo máy hoặc tràn RAM "
            f"(đã từng xảy ra thực tế, xem ghi chú trong main.py). Tự động hạ xuống "
            f"{safe_workers} tiến trình. Muốn ép chạy đúng {requested}, chấp nhận rủi ro và tự "
            f"theo dõi RAM khi chạy."
        )

    return max(1, safe_workers), warnings


def auto_select_workers() -> tuple[int, list[str]]:
    """
    Tự động chọn số tiến trình song song khi người dùng KHÔNG tự chỉ định
    --workers — khác với recommend_safe_workers() (chỉ hạ khi người dùng
    YÊU CẦU vượt an toàn), hàm này tự đề xuất luôn con số an toàn cao nhất
    máy hiện tại đáp ứng được (tối đa MAX_WORKERS), để tận dụng máy khỏe mà
    người dùng không cần tự gõ số hay tự kiểm tra CPU/RAM.
    """
    safe_workers, cpu_count, total_ram_gb, warnings = _compute_safe_workers()
    ram_txt = f"{total_ram_gb:.1f}GB" if total_ram_gb is not None else "không xác định"
    warnings.append(
        f"Không chỉ định --workers — tự động kiểm tra máy ({cpu_count} lõi CPU, {ram_txt} RAM) "
        f"và chọn chạy {safe_workers} tiến trình song song. Dùng --workers N để tự chỉ định số khác."
    )
    return safe_workers, warnings
