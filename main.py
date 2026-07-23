"""
    CLI: nhận PDF + tham số khu vực, chạy toàn bộ pipeline, xuất Excel.

    Không qua web — đây là đường chạy trực tiếp dòng lệnh, dùng chung lõi
    (core/) với web review UI (Giai đoạn 5, chưa xây). Không trùng lặp logic
    nghiệp vụ giữa 2 đường.

    Mặc định chạy TUẦN TỰ, 1 tiến trình duy nhất (core/ocr_pipeline.py) —
    KHÔNG dùng multiprocessing. Trước đây đã thử multiprocessing và bỏ: mỗi
    tiến trình con tự nạp riêng 1 bản EasyOCR+VietOCR (~1-2GB/tiến trình),
    nhiều tiến trình cùng lúc tranh chấp CPU không kiểm soát được — gây treo
    hàng chục phút / tràn RAM thực tế trên máy CPU-only. Mục tiêu tool là
    chạy ổn định, dự đoán được trên CẢ máy yếu (không GPU, ít RAM) — không
    đánh đổi lấy tốc độ chưa chắc đạt được ở mức mặc định. Batch hoá OCR bên
    trong 1 trang (core/ocr_engine.py) vẫn giữ nguyên, không mất lợi ích tốc độ.

    Cờ --workers (tuỳ chọn, mặc định 1) cho phép máy đủ CPU/RAM chủ động bật
    chạy song song nhiều trang cùng lúc (core/ocr_pipeline.process_pdf_parallel).
    core/system_check.py tự kiểm tra CPU/RAM máy trước khi chạy, cảnh báo và
    tự hạ xuống mức an toàn nếu số tiến trình yêu cầu vượt quá — không đổi
    hành vi mặc định, không ép máy yếu chạy song song.

    Cách dùng:

    # 1. Kích hoạt môi trường (làm 1 lần mỗi khi mở terminal mới)
    cd ConvertTool
    source .venv/bin/activate

    # 2. Xem các khu vực đã cấu hình sẵn
    python main.py --list-regions

    # 3. Chạy chuyển đổi PDF → Excel
    python main.py <đường-dẫn-file.pdf> --region <tên-khu-vực>

    # Ví dụ cụ thể với dữ liệu đã có:
    python main.py tests/KVBH.pdf --region dong_nai_bien_hoa

    # Chỉ định nơi lưu file Excel
    python main.py KVBH.pdf --region dong_nai_bien_hoa -o KetQua.xlsx

    # Trên Windows, nếu chưa cấu hình PATH cho poppler
    python main.py KVBH.pdf --region dong_nai_bien_hoa --poppler-path vendor\\poppler\\win
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from core.address_cluster import cluster_rows
from core.excel_export import export_to_excel
from core.ocr_pipeline import process_pdf_parallel, process_pdf_sequential
from core.pdf_pipeline import MAX_PAGES, get_total_page_count
from core.region_config import list_regions, load_region
from core.result_store import build_page_result, flatten_rows, load_job_results, save_page_result
from core.system_check import MAX_WORKERS, recommend_safe_workers


def _default_job_dir(pdf_path: Path) -> Path:
    return pdf_path.parent / f"_job_{pdf_path.stem}"


def _format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}p{s:02d}s"


class _LiveProgress:
    """1 dòng trạng thái cập nhật tại chỗ (\\r) mỗi `interval` giây.

    Chạy tuần tự 1 tiến trình duy nhất (không multiprocessing) nên tại một
    thời điểm luôn ĐÚNG 1 trang đang xử lý — đơn giản hơn nhiều so với bản cũ
    phải theo dõi tập nhiều trang chạy song song qua multiprocessing.Queue.
    Cập nhật trực tiếp từ 2 callback đồng bộ (cùng 1 tiến trình, cùng luồng
    chính gọi core/ocr_pipeline.py):
    - on_column(page_num, label, elapsed_trong_trang): 1 cột vừa OCR xong.
    - on_page_done(page_result, page_num, total_pages): cả trang xong.

    avg_confidence hiển thị là ĐỘ TIN CẬY TRUNG BÌNH do OCR tự báo cáo
    (core/confidence.py), KHÔNG PHẢI "độ chính xác" — không có ground-truth
    để so với đúng/sai thật.
    """

    def __init__(self, interval: float = 5.0):
        self.interval = interval
        self.t_start = time.time()
        self._lock = threading.Lock()
        self._total_pages: int | None = None
        self._pages_done = 0
        self._current_page: int | None = None
        self._current_column = "..."
        self._confidences: list[float] = []
        self._low_conf_rows = 0
        self._total_rows = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def on_column(self, page_num: int, label: str, elapsed_in_page: float) -> None:
        with self._lock:
            self._current_page = page_num
            self._current_column = f"{label} (+{elapsed_in_page:.0f}s)"

    def on_page_done(self, page_result: dict, page_num: int, total_pages: int) -> None:
        with self._lock:
            self._total_pages = total_pages
            self._pages_done = page_num
            self._current_page = page_num
            self._current_column = "xong"
            self._confidences.append(page_result["avg_confidence"])
            self._low_conf_rows += page_result["low_confidence_rows"]
            self._total_rows += len(page_result["rows"])

    def _render(self) -> str:
        with self._lock:
            total = self._total_pages
            done = self._pages_done
            cur_page = self._current_page
            cur_col = self._current_column
            avg_conf = (
                sum(self._confidences) / len(self._confidences) if self._confidences else None
            )

        elapsed = time.time() - self.t_start
        total_txt = str(total) if total is not None else "?"
        eta_txt = "..."
        if total is not None and done > 0:
            eta = (elapsed / done) * (total - done)
            eta_txt = f"~{_format_eta(eta)}"
        conf_txt = f"{avg_conf * 100:.0f}%" if avg_conf is not None else "..."
        cur_txt = f"trang {cur_page}: {cur_col}" if cur_page is not None else "..."

        return (
            f"  Xong {done}/{total_txt} trang | đang xử lý: {cur_txt} "
            f"| tin cậy TB: {conf_txt} | đã chạy {_format_eta(elapsed)} | còn lại {eta_txt}"
        )

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval):
            line = self._render()
            pad = " " * max(0, 110 - len(line))
            print(f"\r{line}{pad}", end="", flush=True)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        line = self._render()
        pad = " " * max(0, 110 - len(line))
        print(f"\r{line}{pad}")  # in trạng thái cuối cùng + xuống dòng, không ghi đè nữa

    def summary(self) -> dict:
        with self._lock:
            avg_conf = sum(self._confidences) / len(self._confidences) if self._confidences else 1.0
            return {
                "avg_confidence": avg_conf,
                "low_confidence_rows": self._low_conf_rows,
                "total_rows": self._total_rows,
                "elapsed": time.time() - self.t_start,
            }


def run(
    pdf_path: str,
    region_name: str,
    output_path: str | None = None,
    poppler_path: str | None = None,
    job_dir: Path | None = None,
    workers: int = 1,
) -> Path:
    """Chạy toàn bộ pipeline, trả về đường dẫn file Excel đã ghi.

    Từng bước tương ứng đúng 1 module core/ — không có logic nghiệp vụ nào
    nằm trực tiếp trong main.py, chỉ gọi/nối các module lại theo đúng thứ tự.
    """
    run_t0 = time.time()

    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(f"Không tìm thấy file PDF: {pdf}")

    total_pages = get_total_page_count(str(pdf), poppler_path)
    if total_pages > MAX_PAGES:
        print(
            f"Cảnh báo: file có {total_pages} trang, vượt quá giới hạn {MAX_PAGES} trang/lần chạy — "
            f"chỉ xử lý {MAX_PAGES} trang đầu, {total_pages - MAX_PAGES} trang còn lại sẽ KHÔNG được xử lý."
        )

    region = load_region(region_name)
    print(f"Khu vực: {region['ward_type']} {region['ward']}, Tỉnh {region['province']}")

    job_dir = job_dir or _default_job_dir(pdf)
    job_dir.mkdir(parents=True, exist_ok=True)
    # Dọn file page_*.json còn sót từ lần chạy TRƯỚC (job_dir cố định theo tên
    # PDF, không đổi mỗi lần chạy) — nếu không dọn, lần chạy này có ít trang
    # hơn lần trước (VD PDF bị thay ngắn hơn nhưng giữ nguyên tên, hoặc lần
    # trước lỗi giữa chừng ở trang xa hơn) sẽ khiến load_job_results() ở cuối
    # đọc nhầm CẢ các trang rác của lần chạy cũ vào kết quả — đã xác nhận
    # thực tế: lỗi âm thầm trộn dữ liệu 2 lần chạy khác nhau, không có cảnh
    # báo. Không ảnh hưởng tính năng "giữ trang đã OCR khi lỗi giữa chừng" —
    # đó là bảo toàn TRONG lần chạy hiện tại, còn dọn ở đây là TRƯỚC khi lần
    # chạy hiện tại bắt đầu.
    for stale in job_dir.glob("page_*.json"):
        stale.unlink()

    effective_workers, worker_warnings = recommend_safe_workers(workers)
    for w in worker_warnings:
        print(f"Cảnh báo: {w}")

    if effective_workers > 1:
        print(f"[1/4] Xử lý PDF song song ({effective_workers} tiến trình)...")
    else:
        print("[1/4] Xử lý PDF tuần tự (1 tiến trình, không multiprocessing)...")
    print(f"  (mỗi trang được ghi ngay ra {job_dir} khi xong — lỗi giữa chừng không mất trang đã OCR)")
    progress = _LiveProgress()
    progress.start()

    def _on_page_done(page_result: dict, page_num: int, total_pages: int) -> None:
        # Ghi kết quả trang NGAY khi vừa xong, không đợi hết toàn bộ PDF —
        # trước đây bước ghi chỉ chạy SAU KHI toàn bộ pipeline trả về hết,
        # nên 1 lỗi giữa chừng (VD bug thư viện OCR không lường trước được)
        # làm mất trắng các trang đã xong trước đó — đã xảy ra thật.
        progress.on_page_done(page_result, page_num, total_pages)
        result = build_page_result(
            page_result["page_num"],
            page_result["rows"],
            page_result["row_indices"],
            page_result["row_boundaries"],
            page_result["col_boundaries"],
        )
        save_page_result(job_dir, page_result["page_num"], result)

    try:
        if effective_workers > 1:
            page_results = process_pdf_parallel(
                str(pdf),
                workers=effective_workers,
                poppler_path=poppler_path,
                region=region,
                on_page_done=_on_page_done,
            )
        else:
            page_results = process_pdf_sequential(
                str(pdf),
                poppler_path=poppler_path,
                region=region,
                on_page_done=_on_page_done,
                on_column=progress.on_column,
            )
    except Exception as e:
        saved = sorted(job_dir.glob("page_*.json"))
        print(
            f"\nLỗi giữa chừng khi OCR: {type(e).__name__}: {e}\n"
            f"Đã lưu an toàn {len(saved)} trang vào {job_dir} trước khi lỗi xảy ra — "
            f"KHÔNG bị mất. Hiện chưa hỗ trợ tự động bỏ qua các trang đã xong khi "
            f"chạy lại (sẽ OCR lại từ đầu), nhưng dữ liệu trang cũ vẫn còn nguyên "
            f"trong thư mục trên nếu cần đối chiếu."
        )
        raise
    finally:
        progress.stop()  # đảm bảo dừng kể cả khi process_pdf_sequential lỗi giữa chừng

    stage1 = progress.summary()
    print(
        f"  Xong sau {_format_eta(stage1['elapsed'])} — {len(page_results)} trang "
        f"| tin cậy TB: {stage1['avg_confidence'] * 100:.0f}% "
        f"| {stage1['low_confidence_rows']}/{stage1['total_rows']} hàng cần xem lại "
        f"(confidence thấp)"
    )
    print(f"[2/4] Đã ghi {len(page_results)} file JSON vào {job_dir} (ghi theo từng trang ở bước trên)")

    print("[3/4] Gộp địa chỉ trùng lặp (address_cluster)...")
    job_results = load_job_results(job_dir)
    all_rows = flatten_rows(job_results)
    cluster_map = cluster_rows(all_rows)
    print(f"  {len(all_rows)} hàng, {len(cluster_map)} dạng địa chỉ chuẩn hoá")

    print("[4/4] Xuất Excel...")
    output = Path(output_path) if output_path else pdf.with_suffix(".xlsx")
    export_to_excel(all_rows, str(output))
    print(f"  Đã ghi: {output} ({len(all_rows)} dòng)")

    total_elapsed = time.time() - run_t0
    print(
        f"\nTổng kết: {len(all_rows)} dòng | thời gian chạy {_format_eta(total_elapsed)} "
        f"| tin cậy TB (OCR tự báo cáo, không phải % đúng thực tế): "
        f"{stage1['avg_confidence'] * 100:.0f}% "
        f"| {stage1['low_confidence_rows']} hàng nên xem lại bằng ảnh gốc"
    )

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuyển đổi danh sách cử tri PDF → Excel (OCR)."
    )
    parser.add_argument("pdf_path", nargs="?", help="Đường dẫn file PDF cần xử lý")
    parser.add_argument("--region", help="Tên khu vực (khớp file trong regions/*.yaml)")
    parser.add_argument("-o", "--output", help="Đường dẫn file Excel xuất ra (mặc định: cùng tên PDF)")
    parser.add_argument("--poppler-path", help="Thư mục chứa binary poppler (cần trên Windows)")
    parser.add_argument("--list-regions", action="store_true", help="Liệt kê các khu vực đã cấu hình rồi thoát")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        choices=range(1, MAX_WORKERS + 1),
        help=(
            f"Số tiến trình OCR chạy song song (1-{MAX_WORKERS}, mặc định 1 = tuần tự, an toàn nhất "
            f"cho máy yếu). Mỗi tiến trình tự nạp riêng model OCR (~1-2GB RAM) — công cụ sẽ tự kiểm "
            f"tra CPU/RAM máy và hạ xuống mức an toàn nếu yêu cầu vượt quá, kèm cảnh báo."
        ),
    )

    args = parser.parse_args()

    if args.list_regions:
        regions = list_regions()
        if not regions:
            print("Chưa có khu vực nào được cấu hình trong regions/.")
        else:
            print("Các khu vực đã cấu hình:")
            for r in regions:
                print(f"  - {r}")
        return

    if not args.pdf_path or not args.region:
        parser.error("cần pdf_path và --region (hoặc dùng --list-regions)")

    try:
        run(
            pdf_path=args.pdf_path,
            region_name=args.region,
            output_path=args.output,
            poppler_path=args.poppler_path,
            workers=args.workers,
        )
    except FileNotFoundError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Lỗi cấu hình: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
