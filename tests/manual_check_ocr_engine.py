"""Script kiểm tra tay cho core/ocr_engine.py + các hàm read_*_column trong
core/cell_readers.py (kiểm tra tích hợp thật, không tự viết lại logic crop).

Chạy: python tests/manual_check_ocr_engine.py [đường-dẫn-pdf] [số-trang]
Mặc định dùng ../Khuvuc16.pdf, trang 1.

Gồm 2 phần:
  PHẦN A — unit test nhanh (không cần nạp model): _split_outliers(),
  _call_with_fallback(), _pad_to_common_size(). Chạy trong <1s.

  PHẦN B — test thật, dùng ĐÚNG các hàm read_*_column() thật của
  cell_readers.py (không tự crop/gọi batch_read_generic thủ công — làm vậy
  từng khiến 1 bug thật bị bỏ sót: quên phóng to ảnh cho STT/ngày/CCCD, gây
  mất 4/9 hàng dữ liệu dù chữ rõ không mờ — xem read_simple_column()). In ra
  TẤT CẢ các cột để mắt kiểm tra nội dung có hợp lý không, theo đúng thứ tự
  cột thật trong bảng.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.pdf_pipeline import (
    convert_pdf_to_images,
    prescan_column_structure,
    compute_page_layout,
    get_col_boundary_candidates,
)
from core.ocr_engine import OcrEngine, _split_outliers, _call_with_fallback, _pad_to_common_size
from core.cell_readers import (
    choose_column_alignment,
    find_data_row_indices,
    read_stt_column,
    read_name_column,
    read_date_column,
    read_checkbox_column,
    read_cccd_column,
    read_ethnic_column,
    read_ghichu_column,
    read_address_columns,
    _resolve_gender_conflict,
)

DEFAULT_PDF = Path(__file__).resolve().parent.parent / "Khuvuc16.pdf"
N_ROWS = 10  # đủ để nhồi qua ranh giới max_batch_size=16 khi nhân với 4 biến thể checkbox


def part_a_unit_tests() -> list[str]:
    print("=== PHẦN A — Unit test (không cần model, không cần PDF) ===")
    problems: list[str] = []

    normal_imgs = [np.zeros((50, 100, 3), dtype=np.uint8) for _ in range(20)]
    outlier_img = np.zeros((2000, 2000, 3), dtype=np.uint8)
    normal_idx, outlier_idx = _split_outliers(normal_imgs + [outlier_img], ratio=5.0)
    print(f"  _split_outliers: 20 ảnh thường + 1 ảnh to bất thường -> "
          f"normal={len(normal_idx)}, outlier={len(outlier_idx)}")
    if outlier_idx != [20] or len(normal_idx) != 20:
        problems.append(f"_split_outliers sai: normal={normal_idx[:3]}..., outlier={outlier_idx}")

    normal_idx2, outlier_idx2 = _split_outliers(normal_imgs, ratio=5.0)
    if outlier_idx2 != []:
        problems.append(f"_split_outliers báo outlier giả trên batch đồng đều: {outlier_idx2}")
    print(f"  _split_outliers: 20 ảnh đồng đều -> outlier={outlier_idx2} (kỳ vọng rỗng)")

    def flaky_call(imgs):
        if len(imgs) > 1:
            raise RuntimeError("giả lập lỗi cả lô (giống cv2.error thật)")
        if imgs[0] == "BAD":
            raise RuntimeError("ảnh này lỗi thật kể cả khi thử riêng lẻ")
        return [f"OK:{imgs[0]}"]

    results = _call_with_fallback(flaky_call, ["a", "BAD", "c"], "test")
    print(f"  _call_with_fallback: input=['a','BAD','c'] -> {results}")
    if results != ["OK:a", None, "OK:c"]:
        problems.append(f"_call_with_fallback sai kết quả: {results} (kỳ vọng ['OK:a', None, 'OK:c'])")

    mixed = [np.zeros((40, 60), dtype=np.uint8), np.zeros((50, 70, 3), dtype=np.uint8)]
    padded = _pad_to_common_size(mixed)
    shapes = [p.shape for p in padded]
    print(f"  _pad_to_common_size: input shapes {[m.shape for m in mixed]} -> output shapes {shapes}")
    if padded[0].shape[:2] != (50, 70) or padded[1].shape[:2] != (50, 70):
        problems.append(f"_pad_to_common_size không pad đúng kích thước lớn nhất: {shapes}")

    print(f"\nKết quả Phần A: {'OK' if not problems else f'{len(problems)} VẤN ĐỀ'}")
    for p in problems:
        print(f"  - {p}")
    return problems


def _print_col(label: str, results, expected_n: int, problems: list[str]) -> None:
    if len(results) != expected_n:
        problems.append(f"{label}: trả về {len(results)} kết quả, kỳ vọng {expected_n}")
    for i, r in enumerate(results):
        print(f"    Hàng {i + 1}: text={r.text!r} confidence={r.confidence:.2f}")


def part_b_real_ocr_tests(pdf_path: Path, page_num: int = 1) -> list[str]:
    print(f"\n=== PHẦN B — Test thật (dùng đúng hàm read_*_column) trên {pdf_path.name}, trang {page_num} ===")
    problems: list[str] = []

    print(f"Convert {pdf_path.name} + tính row/col boundaries (trang {page_num})...")
    images = convert_pdf_to_images(str(pdf_path))
    col_global, all_lines_per_page = prescan_column_structure(images)
    y_lines, x_lines = all_lines_per_page[page_num - 1]
    img = images[page_num - 1]
    img_np_rgb = np.array(img)
    row_boundaries, col_boundaries, col_src = compute_page_layout(
        y_lines, x_lines, col_global, img.size[1], page_num
    )
    print(f"  col_src={col_src}, {len(row_boundaries) - 1} hàng thô (chưa lọc header) trên trang {page_num}")

    print("\nNạp OcrEngine (EasyOCR + VietOCR)...")
    t0 = time.time()
    engine = OcrEngine()
    print(f"  Xong sau {time.time() - t0:.1f}s")

    # Áp lại ĐÚNG bước xác thực nội dung mà core/ocr_pipeline.py làm khi thiếu
    # đường kẻ dọc (col_src bắt đầu bằng "aligned(subset" hoặc "local_gap(")
    # — thiếu bước này, script test sẽ dùng nhầm giả thuyết hình học SAI
    # (candidates[0], chưa xác thực) và mọi cột sẽ lệch, dù bug ở
    # ocr_pipeline.py đã sửa xong (xem manual_check_col_alignment_fix.py).
    if col_src.startswith("aligned(subset") or col_src.startswith("local_gap("):
        candidates = get_col_boundary_candidates(x_lines, col_global)
        if candidates:
            col_boundaries, col_src = choose_column_alignment(
                engine, img_np_rgb, row_boundaries, candidates
            )
            print(f"  Sau xác thực nội dung: col_src={col_src}")

    all_row_indices = find_data_row_indices(engine, img_np_rgb, row_boundaries, col_boundaries)
    row_indices = all_row_indices[:N_ROWS]
    n_rows = len(row_indices)
    print(f"  find_data_row_indices lọc còn {len(all_row_indices)} hàng dữ liệu thật, dùng {n_rows} hàng đầu để test")
    if n_rows == 0:
        problems.append("find_data_row_indices không tìm được hàng dữ liệu nào — không thể tiếp tục Phần B")
        return problems

    print(f"\n[STT]")
    t0 = time.time()
    _print_col("STT", read_stt_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries),
                n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Họ và tên]")
    t0 = time.time()
    name_results = read_name_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    _print_col("Tên", name_results, n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Ngày tháng năm sinh]")
    t0 = time.time()
    _print_col("Ngày sinh", read_date_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries),
                n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Nam] (checkbox, TRƯỚC khi xử lý xung đột)")
    t0 = time.time()
    nam_raw = read_checkbox_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries[3], col_boundaries[4])
    _print_col("Nam", nam_raw, n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Nữ] (checkbox, TRƯỚC khi xử lý xung đột)")
    t0 = time.time()
    nu_raw = read_checkbox_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries[4], col_boundaries[5])
    _print_col("Nữ", nu_raw, n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Nam/Nữ SAU khi _resolve_gender_conflict() — dùng tên suy luận khi cả 2 đều X]")
    nam_fixed, nu_fixed = _resolve_gender_conflict(name_results, nam_raw, nu_raw)
    for i in range(n_rows):
        tag = ""
        if nam_raw[i].text == "X" and nu_raw[i].text == "X":
            tag = "  <- ĐÃ XUNG ĐỘT, tự sửa theo tên"
        print(f"    Hàng {i + 1}: Nam={nam_fixed[i].text!r} Nữ={nu_fixed[i].text!r}{tag}")

    print(f"\n[Số căn cước]")
    t0 = time.time()
    _print_col("CCCD", read_cccd_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries),
                n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Dân tộc]")
    t0 = time.time()
    _print_col("Dân tộc", read_ethnic_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries),
                n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Địa chỉ: Thường trú / Tạm trú / Nơi ở hiện tại]")
    t0 = time.time()
    thuong_tru, tam_tru, hien_tai = read_address_columns(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries)
    if len(thuong_tru) != n_rows or len(tam_tru) != n_rows or len(hien_tai) != n_rows:
        problems.append("read_address_columns: sai số lượng kết quả ở 1 trong 3 cột địa chỉ")
    for i in range(n_rows):
        print(f"    Hàng {i + 1}:")
        print(f"      Thường trú:     {thuong_tru[i].text!r} (conf={thuong_tru[i].confidence:.2f})")
        print(f"      Tạm trú:        {tam_tru[i].text!r} (conf={tam_tru[i].confidence:.2f})")
        print(f"      Nơi ở hiện tại: {hien_tai[i].text!r} (conf={hien_tai[i].confidence:.2f})")
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Bầu cử ĐBQH] (checkbox)")
    t0 = time.time()
    _print_col(
        "Bầu cử ĐBQH",
        read_checkbox_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries[10], col_boundaries[11]),
        n_rows, problems,
    )
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Tỉnh/thành phố] (checkbox)")
    t0 = time.time()
    _print_col(
        "Tỉnh/TP",
        read_checkbox_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries[11], col_boundaries[12]),
        n_rows, problems,
    )
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Xã/phường/đặc khu] (checkbox)")
    t0 = time.time()
    _print_col(
        "Xã/phường",
        read_checkbox_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries[12], col_boundaries[13]),
        n_rows, problems,
    )
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\n[Ghi chú]")
    t0 = time.time()
    _print_col("Ghi chú", read_ghichu_column(engine, img_np_rgb, row_boundaries, row_indices, col_boundaries),
                n_rows, problems)
    print(f"  ({time.time() - t0:.1f}s)")

    print(f"\nKết quả Phần B: {'OK' if not problems else f'{len(problems)} VẤN ĐỀ'}")
    for p in problems:
        print(f"  - {p}")
    return problems


def main():
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    page_num = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if not pdf_path.exists():
        print(f"Không tìm thấy {pdf_path}")
        print(f"Cách dùng: python {Path(__file__).name} [đường-dẫn-pdf] [số-trang]")
        return

    problems = part_a_unit_tests()
    problems += part_b_real_ocr_tests(pdf_path, page_num)

    print("\n=== KẾT QUẢ TỔNG ===")
    if problems:
        print(f"CÓ {len(problems)} VẤN ĐỀ — xem chi tiết ở trên.")
        sys.exit(1)
    else:
        print("KHÔNG PHÁT HIỆN VẤN ĐỀ. Giai đoạn 2 (ocr_engine.py + cell_readers read_*_column) ỔN.")


if __name__ == "__main__":
    main()
