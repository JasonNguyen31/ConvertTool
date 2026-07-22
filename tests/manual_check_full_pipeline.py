"""Test end-to-end TOÀN BỘ core (Giai đoạn 1-4) trên PDF thật, xuất file Excel
thật — không mock, không giả lập.

Luồng: pdf_pipeline.process_pdf_parallel() [multiprocessing + region config]
  -> result_store.build_page_result() mỗi trang [gắn confidence + bbox]
  -> result_store.save_page_result() [ghi JSON, giống luồng thật CLI sẽ dùng]
  -> result_store.load_job_results() + flatten_rows() [đọc lại từ JSON, không
     dùng thẳng object trong bộ nhớ — kiểm chứng luôn cả việc ghi/đọc JSON đúng]
  -> excel_export.export_to_excel() [renumber STT + xuất .xlsx thật]

Chạy: python tests/manual_check_full_pipeline.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pdf_pipeline import process_pdf_parallel
from core.region_config import load_region
from core.result_store import build_page_result, save_page_result, load_job_results, flatten_rows
from core.excel_export import export_to_excel

PDF_PATH = Path(__file__).parent / "KVBH.pdf"
JOB_DIR = Path(__file__).parent / "_manual_check_output" / "job_kvbh"
XLSX_PATH = Path(__file__).parent / "_manual_check_output" / "KVBH_output.xlsx"


def main():
    region = load_region("dong_nai_bien_hoa")
    print(f"Khu vực: {region['ward_type']} {region['ward']}, Tỉnh {region['province']}\n")

    print(f"[1/3] Chạy process_pdf_parallel() trên {PDF_PATH.name} (4 tiến trình)...")
    t0 = time.time()
    page_results = process_pdf_parallel(str(PDF_PATH), num_workers=4, region=region)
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
