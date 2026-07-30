"""
Điều phối OCR toàn bộ PDF.

Mặc định chạy TUẦN TỰ, 1 tiến trình duy nhất (process_pdf_sequential) — an
toàn trên máy CPU-only yếu, ít RAM (xem ghi chú trong main.py). Tuỳ chọn
process_pdf_parallel() chạy nhiều tiến trình song song theo trang (mỗi tiến
trình tự nạp riêng 1 bản OcrEngine) cho máy đủ CPU/RAM — do người dùng chủ
động chọn qua cờ --workers, có kiểm tra cấu hình máy trước (core/system_check.py).

Là điểm nối duy nhất giữa pdf_pipeline.py (cấu trúc trang) và cell_readers.py
(OCR từng cột) cho luồng CLI — pdf_pipeline.py không biết gì về OCR,
cell_readers.py không biết gì về việc lặp qua nhiều trang.
"""

from __future__ import annotations

import multiprocessing
import time
from typing import Callable

import numpy as np

from core.cell_readers import (
    choose_column_alignment,
    find_data_row_indices,
    read_page_given_row_indices,
    read_stt_column,
)
from core.confidence import score_rows
from core.ocr_engine import OcrEngine
from core.pdf_pipeline import (
    MAX_PAGES,
    compute_page_layout,
    convert_pdf_to_images,
    get_col_boundary_candidates,
    prescan_column_structure,
)


def _ocr_one_page(
    engine: OcrEngine,
    page_num: int,
    img_np_rgb: np.ndarray,
    row_boundaries: list[int],
    col_boundaries: list[int],
    col_src: str,
    x_lines: list[int],
    col_global: list[int],
    region: dict | None,
    on_column: Callable[[str], None] | None = None,
) -> dict:
    """
    OCR đầy đủ 1 trang (đã biết row/col boundaries hình học) bằng 1 `engine`
    đã nạp sẵn — dùng chung cho cả process_pdf_sequential() (engine dùng
    chung cho mọi trang) và process_pdf_parallel() (mỗi tiến trình con 1
    engine riêng, gọi hàm này cho từng trang được giao).
    """
    # Luôn xác thực lại col_boundaries bằng nội dung OCR (STT+Họ và tên ở vài
    # hàng đầu) — KỂ CẢ khi compute_page_layout() đếm đủ NUM_COLS+1 đường kẻ
    # ("per-page", trước đây được tin dùng thẳng không kiểm tra). Đã xác nhận
    # thực tế (khuvuc16.pdf): 1 vệt mờ lề bị nhận nhầm thành đường kẻ cột +ĐỒNG
    # THỜI 1 đường kẻ mép thật bị dò thiếu có thể TRIỆT TIÊU NHAU về số lượng
    # (vẫn đúng NUM_COLS+1) trong khi vị trí sai hoàn toàn — chỉ dựa vào đếm
    # số lượng không đủ để phát hiện, gây lệch cột âm thầm trên diện rộng
    # (>50% số trang của file đó). get_col_boundary_candidates() giờ sinh ứng
    # viên cho cả 3 trường hợp thiếu/đủ/thừa.
    candidates = get_col_boundary_candidates(x_lines, col_global)
    if candidates:
        col_boundaries, col_src = choose_column_alignment(engine, img_np_rgb, row_boundaries, candidates)

    row_indices = find_data_row_indices(engine, img_np_rgb, row_boundaries, col_boundaries)
    if on_column is not None:
        on_column("lọc hàng dữ liệu (STT+Tên)")
    rows = read_page_given_row_indices(
        engine, img_np_rgb, row_boundaries, col_boundaries, row_indices, region,
        on_column=on_column,
    )

    row_confidences = score_rows(rows)
    avg_confidence = (
        float(np.mean([rc.row_confidence for rc in row_confidences])) if row_confidences else 1.0
    )
    low_confidence_rows = sum(1 for rc in row_confidences if rc.low_confidence_cols)

    # OCR RIÊNG số STT của vài hàng dữ liệu ĐẦU trang (không dùng để xuất STT
    # cho MỌI hàng — cột STT kém tin cậy, dễ đọc sai như "7" -> "1715"), chỉ
    # để main.py biết file này nên đánh số bắt đầu từ đâu (VD 1 file danh
    # sách nối tiếp 1 khu vực lớn có thể bắt đầu từ 615 chứ không phải 1) —
    # renumber_stt() vẫn tự +1 tuần tự cho các hàng sau, KHÔNG OCR thêm hàng
    # nào khác ngoài số này.
    #
    # LẤY NHIỀU HÀNG (không chỉ 1) — xác nhận thực tế: OCR 1 ký tự số đơn lẻ
    # (VD "1") không đủ ngữ cảnh, dễ đọc lẫn thêm ký tự rác (VD ra "10") dù
    # ảnh gốc chỉ có "1". main.py._resolve_stt_start() đối chiếu NHIỀU hàng
    # liên tiếp (phải tăng đúng +1 mỗi hàng) trước khi tin, thay vì tin mù 1
    # lần đọc duy nhất.
    first_rows_stt_texts: list[str] = []
    if row_indices:
        probe_indices = row_indices[:5]
        probe_results = read_stt_column(engine, img_np_rgb, row_boundaries, probe_indices, col_boundaries)
        first_rows_stt_texts = [r.text.strip() for r in probe_results]

    return {
        "page_num": page_num,
        "rows": rows,
        "row_indices": row_indices,
        "row_boundaries": row_boundaries,
        "col_boundaries": col_boundaries,
        "avg_confidence": avg_confidence,
        "low_confidence_rows": low_confidence_rows,
        "first_rows_stt_texts": first_rows_stt_texts,
    }


def _prepare_pages(
    pdf_path: str, poppler_path: str | None, max_pages: int = MAX_PAGES
) -> tuple[list[dict], list[int]]:
    """
    Chuẩn bị dữ liệu dùng chung trước khi OCR: convert ảnh + dò cấu trúc cột
    toàn file + layout hình học từng trang (không OCR, rẻ). Trả về (danh sách
    dict mỗi trang: page_num/img_np_rgb/row_boundaries/col_boundaries/
    col_src/x_lines/col_global, col_global chung cả file) — dùng cho cả 2
    luồng tuần tự/song song. max_pages: giới hạn số trang đầu xử lý (mặc
    định MAX_PAGES) — dùng để test nhanh 1 phần nhỏ file PDF dài.
    """
    images = convert_pdf_to_images(pdf_path, poppler_path, max_pages=max_pages)
    col_global, all_lines_per_page = prescan_column_structure(images)

    pages: list[dict] = []
    for page_idx, img in enumerate(images):
        page_num = page_idx + 1
        y_lines, x_lines = all_lines_per_page[page_idx]
        img_h = img.size[1]
        row_boundaries, col_boundaries, col_src = compute_page_layout(
            y_lines, x_lines, col_global, img_h, page_num
        )
        pages.append(
            {
                "page_num": page_num,
                "img_np_rgb": np.array(img),
                "row_boundaries": row_boundaries,
                "col_boundaries": col_boundaries,
                "col_src": col_src,
                "x_lines": x_lines,
                "col_global": col_global,
            }
        )
    return pages, col_global


# Số trang xử lý liên tiếp trước khi NẠP LẠI OcrEngine từ đầu (không chỉ
# clear_device_cache()) — xem ghi chú chi tiết trong process_pdf_sequential().
_ENGINE_RELOAD_INTERVAL = 15


def process_pdf_sequential(
    pdf_path: str,
    poppler_path: str | None = None,
    region: dict | None = None,
    on_page_done: Callable[[dict, int, int], None] | None = None,
    on_column: Callable[[int, str, float], None] | None = None,
    max_pages: int = MAX_PAGES,
) -> list[dict]:
    """
    Pipeline đầy đủ: PDF → ảnh → dò cấu trúc bảng → OCR tuần tự từng trang, 1
    tiến trình duy nhất, dùng lại 1 OcrEngine cho mọi trang.

    Nạp lại engine hoàn toàn mỗi _ENGINE_RELOAD_INTERVAL trang (không chỉ
    clear_device_cache()) — bộ nhớ GPU MPS tích luỹ qua nhiều trang gây điểm
    nghẽn cực đoan (từng thấy 300-900s cho 1 bước OCR ở trang cuối file dài).

    on_page_done(page_result, page_num, total_pages): gọi sau mỗi trang.
    on_column(page_num, label, elapsed_seconds): gọi sau mỗi cột trong trang.
    max_pages: giới hạn số trang đầu xử lý.

    Trả về list[dict], mỗi phần tử: page_num, rows, row_indices,
    row_boundaries, col_boundaries, avg_confidence, low_confidence_rows.
    """
    engine = OcrEngine()
    pages, _col_global = _prepare_pages(pdf_path, poppler_path, max_pages=max_pages)
    total_pages = len(pages)

    page_results: list[dict] = []
    for pages_done, page in enumerate(pages):
        page_num = page["page_num"]
        t_page = time.time()

        if pages_done > 0 and pages_done % _ENGINE_RELOAD_INTERVAL == 0:
            del engine
            engine = OcrEngine()

        def _log_column(label: str, _page_num: int = page_num) -> None:
            """Chuyển tiếp callback on_column, tự tính thời gian đã trôi qua trong trang hiện tại."""
            if on_column is not None:
                on_column(_page_num, label, time.time() - t_page)

        result = _ocr_one_page(
            engine,
            page_num,
            page["img_np_rgb"],
            page["row_boundaries"],
            page["col_boundaries"],
            page["col_src"],
            page["x_lines"],
            page["col_global"],
            region,
            on_column=_log_column,
        )
        page_results.append(result)
        engine.clear_device_cache()

        if on_page_done is not None:
            on_page_done(result, page_num, total_pages)

    return page_results


# ---------------------------------------------------------------------------
# Chạy song song nhiều tiến trình (tuỳ chọn, do người dùng chủ động bật qua
# --workers) — mỗi tiến trình con tự nạp riêng 1 OcrEngine. Xem
# core/system_check.py để biết cách chọn số tiến trình an toàn theo cấu hình
# máy trước khi gọi hàm này.
# ---------------------------------------------------------------------------

_worker_engine: OcrEngine | None = None
_worker_region: dict | None = None
_worker_pages_done = 0


def _init_worker(region: dict | None, workers: int) -> None:
    """
    Chạy 1 lần khi mỗi tiến trình con khởi động: giới hạn số luồng CPU của
    torch/opencv trong tiến trình này = tổng-core / số-tiến-trình.

    torch mặc định TỰ dùng HẾT số core CPU của máy cho tính toán intra-op
    trong MỖI tiến trình — nếu không giới hạn, chạy N tiến trình song song sẽ
    khiến N tiến trình cùng tranh nhau đòi hết core (oversubscription), làm
    tổng thời gian chạy CHẬM HƠN cả chạy 1 tiến trình duy nhất (đã xác nhận
    thực tế: --workers 2 chậm hơn --workers 1). Chia đều số core cho từng
    tiến trình để tổng số luồng dùng ra không vượt quá số core thật.
    """
    import os

    import cv2
    import torch

    threads_per_worker = max(1, (os.cpu_count() or 1) // max(1, workers))
    torch.set_num_threads(threads_per_worker)
    cv2.setNumThreads(threads_per_worker)

    global _worker_engine, _worker_region
    _worker_engine = OcrEngine()
    _worker_region = region


def _worker_process_page(task: dict) -> dict:
    """Hàm chạy trong tiến trình con của Pool: OCR 1 trang bằng _worker_engine
    (nạp lại engine định kỳ, xem ghi chú bên dưới)."""
    global _worker_engine, _worker_region, _worker_pages_done
    assert _worker_engine is not None

    # Mỗi tiến trình con xử lý NHIỀU trang tuần tự qua vòng đời của Pool
    # (chunksize=1 chỉ quyết định lấy task nào, không tự khởi động lại tiến
    # trình) — cùng rủi ro tích luỹ bộ nhớ GPU MPS như process_pdf_sequential(),
    # xem ghi chú chi tiết ở đó. Nạp lại engine mỗi _ENGINE_RELOAD_INTERVAL
    # trang/tiến trình con.
    if _worker_pages_done > 0 and _worker_pages_done % _ENGINE_RELOAD_INTERVAL == 0:
        del _worker_engine
        _worker_engine = OcrEngine()
    _worker_pages_done += 1

    result = _ocr_one_page(
        _worker_engine,
        task["page_num"],
        task["img_np_rgb"],
        task["row_boundaries"],
        task["col_boundaries"],
        task["col_src"],
        task["x_lines"],
        task["col_global"],
        _worker_region,
        on_column=None,  # không có cách báo tiến độ cấp-cột xuyên tiến trình gọn gàng — chỉ báo cấp-trang
    )
    _worker_engine.clear_device_cache()  # tránh tích luỹ bộ nhớ GPU qua nhiều trang — xem OcrEngine.clear_device_cache
    return result


def process_pdf_parallel(
    pdf_path: str,
    workers: int,
    poppler_path: str | None = None,
    region: dict | None = None,
    on_page_done: Callable[[dict, int, int], None] | None = None,
    max_pages: int = MAX_PAGES,
) -> list[dict]:
    """
    Như process_pdf_sequential(), nhưng OCR nhiều trang CÙNG LÚC bằng
    `workers` tiến trình (multiprocessing.Pool) — mỗi tiến trình tự nạp riêng
    1 OcrEngine (~1-2GB RAM/tiến trình). Không có tiến độ cấp-cột (on_column)
    trong chế độ này — chỉ báo được khi 1 trang xong hoàn toàn, vì các cột
    được OCR bên trong tiến trình con. max_pages: giới hạn số trang đầu xử
    lý (mặc định MAX_PAGES) — dùng để test nhanh 1 phần nhỏ file PDF dài.

    Trả về list[dict] ĐÃ SẮP THEO SỐ TRANG (dù các trang có thể hoàn thành
    không theo thứ tự do chạy song song).
    """
    pages, _col_global = _prepare_pages(pdf_path, poppler_path, max_pages=max_pages)
    total_pages = len(pages)

    page_results: list[dict] = []
    with multiprocessing.Pool(processes=workers, initializer=_init_worker, initargs=(region, workers)) as pool:
        for result in pool.imap_unordered(_worker_process_page, pages, chunksize=1):
            page_results.append(result)
            if on_page_done is not None:
                on_page_done(result, result["page_num"], total_pages)

    page_results.sort(key=lambda r: r["page_num"])
    return page_results
