"""Test end-to-end TOÀN BỘ core trên PDF thật, xuất file Excel thật — không
mock, không giả lập.

Luồng: ocr_pipeline.process_pdf_sequential() [tuần tự, 1 tiến trình, region config]
  -> result_store.build_page_result() mỗi trang [gắn confidence + bbox]
  -> result_store.save_page_result() [ghi JSON, giống luồng thật CLI sẽ dùng]
  -> result_store.load_job_results() + flatten_rows() [đọc lại từ JSON, không
     dùng thẳng object trong bộ nhớ — kiểm chứng luôn cả việc ghi/đọc JSON đúng]
  -> excel_export.export_to_excel() [renumber STT + xuất .xlsx thật]

Chạy: python tests/manual_check_full_pipeline.py [đường-dẫn-pdf]
Mặc định dùng ../Khuvuc16.pdf (đổi bằng cách truyền đường dẫn khác).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.ocr_pipeline import process_pdf_sequential
from core.region_config import load_region
from core.result_store import build_page_result, save_page_result, load_job_results, flatten_rows
from core.excel_export import export_to_excel

DEFAULT_PDF = Path(__file__).resolve().parent.parent / "Khuvuc16.pdf"
JOB_DIR = Path(__file__).parent / "_manual_check_output" / "job_full_pipeline"
XLSX_PATH = Path(__file__).parent / "_manual_check_output" / "full_pipeline_output.xlsx"


def main():
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    if not pdf_path.exists():
        print(f"Không tìm thấy {pdf_path}")
        print(f"Cách dùng: python {Path(__file__).name} [đường-dẫn-pdf]")
        return

    region = load_region("dong_nai_bien_hoa")
    print(f"Khu vực: {region['ward_type']} {region['ward']}, Tỉnh {region['province']}\n")

    def _on_column(page_num, label, elapsed):
        print(f"    [Trang {page_num}] xong cột: {label} (+{elapsed:.0f}s)")

    print(f"[1/3] Chạy process_pdf_sequential() trên {pdf_path.name} (tuần tự, 1 tiến trình)...")
    t0 = time.time()
    page_results = process_pdf_sequential(str(pdf_path), region=region, on_column=_on_column)
    print(f"  Xong sau {time.time() - t0:.1f}s — {len(page_results)} trang\n")

    print("[2/3] Ghi result_store JSON mỗi trang...")
    for pr in page_results:
        result = build_page_result(
            pr["page_num"], pr["rows"], pr["row_indices"], pr["row_boundaries"], pr["col_boundaries"]
        )
        path = save_page_result(JOB_DIR, pr["page_num"], result)
        n_rows = len(result["rows"])
        n_low = sum(1 for r in result["rows"] if r["row_confidence"] < 0.35)
        print(f"  Trang {pr['page_num']}: {n_rows} hàng ({n_low} hàng có ô confidence thấp) -> {path.name}")

    print("\n[3/3] Đọc lại JSON từ đĩa (không dùng object trong bộ nhớ) + xuất Excel...")
    job_results = load_job_results(JOB_DIR)
    all_rows = flatten_rows(job_results)
    print(f"  Tổng {len(all_rows)} hàng dữ liệu từ {len(job_results)} trang")

    XLSX_PATH.parent.mkdir(exist_ok=True)
    export_to_excel(all_rows, str(XLSX_PATH))
    print(f"  Đã ghi: {XLSX_PATH}")

    print("\n=== Xong toàn bộ end-to-end ===")


if __name__ == "__main__":
    main()
