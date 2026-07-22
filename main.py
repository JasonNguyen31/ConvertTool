"""
    CLI: nhận PDF + tham số khu vực, chạy toàn bộ pipeline, xuất Excel.

    Không qua web — đây là đường chạy trực tiếp dòng lệnh, dùng chung lõi
    (core/) với web review UI (Giai đoạn 5, chưa xây). Không trùng lặp logic
    nghiệp vụ giữa 2 đường.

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

    # Giảm số tiến trình song song (khuyến nghị =1 hoặc =2 trên máy Mac dùng GPU — 
    # xem ghi chú: 4 tiến trình tranh chấp GPU làm chậm hơn, không nhanh hơn)
    python main.py KVBH.pdf --region dong_nai_bien_hoa --workers 2

    # Trên Windows, nếu chưa cấu hình PATH cho poppler
    python main.py KVBH.pdf --region dong_nai_bien_hoa --poppler-path vendor\poppler\win
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from core.address_cluster import cluster_rows
from core.excel_export import export_to_excel
from core.pdf_pipeline import process_pdf_parallel
from core.region_config import list_regions, load_region
from core.result_store import build_page_result, flatten_rows, load_job_results, save_page_result


def _default_job_dir(pdf_path: Path) -> Path:
    return pdf_path.parent / f"_job_{pdf_path.stem}"


def run(
    pdf_path: str,
    region_name: str,
    output_path: str | None = None,
    num_workers: int = 4,
    poppler_path: str | None = None,
    job_dir: Path | None = None,
) -> Path:
    """Chạy toàn bộ pipeline, trả về đường dẫn file Excel đã ghi.

    Từng bước tương ứng đúng 1 module core/ — không có logic nghiệp vụ nào
    nằm trực tiếp trong main.py, chỉ gọi/nối các module lại theo đúng thứ tự.
    """
    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(f"Không tìm thấy file PDF: {pdf}")

    region = load_region(region_name)
    print(f"Khu vực: {region['ward_type']} {region['ward']}, Tỉnh {region['province']}")

    job_dir = job_dir or _default_job_dir(pdf)

    print(f"[1/4] Xử lý PDF song song ({num_workers} tiến trình)...")
    t0 = time.time()
    page_results = process_pdf_parallel(
        str(pdf), poppler_path=poppler_path, num_workers=num_workers, region=region
    )
    print(f"  Xong sau {time.time() - t0:.1f}s — {len(page_results)} trang")

    print("[2/4] Ghi kết quả trung gian (result_store)...")
    for pr in page_results:
        result = build_page_result(
            pr["page_num"], pr["rows"], pr["row_indices"], pr["row_boundaries"], pr["col_boundaries"]
        )
        save_page_result(job_dir, pr["page_num"], result)
    print(f"  Đã ghi {len(page_results)} file JSON vào {job_dir}")

    print("[3/4] Gộp địa chỉ trùng lặp (address_cluster)...")
    job_results = load_job_results(job_dir)
    all_rows = flatten_rows(job_results)
    cluster_map = cluster_rows(all_rows)
    print(f"  {len(all_rows)} hàng, {len(cluster_map)} dạng địa chỉ chuẩn hoá")

    print("[4/4] Xuất Excel...")
    output = Path(output_path) if output_path else pdf.with_suffix(".xlsx")
    export_to_excel(all_rows, str(output))
    print(f"  Đã ghi: {output} ({len(all_rows)} dòng)")

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuyển đổi danh sách cử tri PDF → Excel (OCR)."
    )
    parser.add_argument("pdf_path", nargs="?", help="Đường dẫn file PDF cần xử lý")
    parser.add_argument("--region", help="Tên khu vực (khớp file trong regions/*.yaml)")
    parser.add_argument("-o", "--output", help="Đường dẫn file Excel xuất ra (mặc định: cùng tên PDF)")
    parser.add_argument("--workers", type=int, default=4, help="Số tiến trình song song (mặc định 4)")
    parser.add_argument("--poppler-path", help="Thư mục chứa binary poppler (cần trên Windows)")
    parser.add_argument("--list-regions", action="store_true", help="Liệt kê các khu vực đã cấu hình rồi thoát")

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
            num_workers=args.workers,
            poppler_path=args.poppler_path,
        )
    except FileNotFoundError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Lỗi cấu hình: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
