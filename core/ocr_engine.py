"""
Wrap EasyOCR/VietOCR, chịu trách nhiệm batch hoá lệnh gọi OCR theo cột/trang.

Không chứa logic cleaning/regex theo loại ô (STT, ngày, CCCD...) — đó là việc
của cell_readers.py và text_cleaning.py. Module này chỉ biết "OCR một batch
ảnh, trả về text + confidence", không biết ô đó thuộc cột nào.

Cơ sở batch hoá:
- EasyOCR.readtext_batched(): gọi model detector MỘT LẦN cho toàn bộ batch
(self.detect(img, ...) nhận mảng đã stack) — batch forward pass thật.
Yêu cầu mọi ảnh trong batch cùng kích thước, nên phải pad trước khi gọi.
- VietOCR Predictor.predict_batch(): tự động gom ảnh theo bucket cùng chiều
rộng sau resize, forward pass theo từng bucket — không cần ảnh cùng size.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
import torch
from PIL import Image

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
warnings.filterwarnings("ignore", message=".*torch.load.*weights_only.*")


@dataclass
class CellOcrResult:
    text: str
    confidence: float


def _call_with_fallback(call_batch, images: list, label: str) -> list:
    """
    Gọi call_batch(images) theo cả lô; nếu lỗi, thử lại từng ảnh riêng lẻ để
    1 ảnh lỗi không làm mất kết quả của cả lô. Ảnh vẫn lỗi khi thử riêng lẻ
    thì trả None đúng vị trí đó — nơi gọi coi None như kết quả rỗng.
    """
    try:
        return call_batch(images)
    except Exception as e:
        print(
            f"  [OcrEngine] Batch {label} lỗi ({type(e).__name__}: {e}) "
            f"— thử lại từng ảnh riêng lẻ trong lô ({len(images)} ảnh)."
        )
        results = []
        for img in images:
            try:
                results.append(call_batch([img])[0])
            except Exception as e2:
                print(
                    f"  [OcrEngine] 1 ảnh vẫn lỗi khi OCR riêng lẻ "
                    f"({type(e2).__name__}: {e2}) — bỏ qua, coi ô đó là rỗng."
                )
                results.append(None)
        return results


def _detect_device() -> str:
    """Chọn thiết bị chạy model theo thứ tự ưu tiên: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class OcrEngine:
    """
    Nạp EasyOCR + VietOCR một lần, cung cấp OCR theo batch cho cả pipeline —
    dùng lại cho mọi trang, không nạp lại model mỗi trang.
    """

    def __init__(self, langs: list[str] | None = None):
        """Khởi tạo EasyOCR reader và VietOCR predictor, tự chọn thiết bị (CPU/GPU)."""
        import easyocr

        self.device = _detect_device()
        use_gpu = self.device in ("mps", "cuda")
        print(f"  EasyOCR device: {self.device}")
        self.easyocr_reader = easyocr.Reader(langs or ["vi", "en"], gpu=use_gpu, verbose=False)

        self.viet_predictor = self._init_vietocr(self.device)

    def clear_device_cache(self) -> None:
        """
        Giải phóng bộ nhớ GPU tích luỹ (MPS/CUDA) — gọi sau mỗi trang OCR
        xong. PyTorch trên MPS (GPU Apple Silicon) không tự giải phóng bộ
        nhớ trung gian đáng tin cậy như CUDA: qua nhiều trang, bộ nhớ không
        còn dùng vẫn bị giữ lại, cộng dồn tới khi tràn GPU (đã xác nhận thực
        tế: "MPS backend out of memory" ở khoảng trang 5-8 của 1 PDF 50
        trang, dù chỉ chạy 1 tiến trình duy nhất — không liên quan
        --workers). Khi tràn, các batch OCR lỗi hàng loạt và bị coi là rỗng
        qua cơ chế fallback (_call_with_fallback), làm confidence tụt dần
        theo thời gian chạy chứ không phải do lỗi nhất thời.
        """
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _init_vietocr(device: str):
        """Nạp VietOCR predictor; trả về None nếu không khởi động được (fallback sang EasyOCR ở nơi gọi)."""
        try:
            from vietocr.tool.predictor import Predictor
            from vietocr.tool.config import Cfg

            config = Cfg.load_config_from_name("vgg_transformer")
            config["device"] = device
            config["predictor"]["beamsearch"] = False
            print(f"  VietOCR device: {device}")
            # VietOCR tự print "Model weight ... exists. Ignore download!" ra
            # stdout khi nạp model — không phải lỗi, chỉ là log nội bộ thư
            # viện, nuốt nó đi để CLI output gọn.
            with contextlib.redirect_stdout(io.StringIO()):
                return Predictor(config)
        except Exception as e:
            print(f"  Không khởi động được VietOCR ({e}). Dùng EasyOCR thay thế.")
            return None

    # ---- EasyOCR: batch theo cột, dùng cho ô không cần đọc tiếng Việt có dấu ----
    # (STT, ngày sinh, checkbox, CCCD, dân tộc )

    def batch_read_generic(
        self,
        cell_images: list[np.ndarray],
        allowlist: str | None = None,
        text_threshold: float = 0.7,
        low_text: float = 0.4,
        contrast_ths: float = 0.1,
        adjust_contrast: float = 0.5,
        max_outlier_area_ratio: float = 5.0,
        max_batch_size: int = 32,
    ) -> list[CellOcrResult]:
        """
        OCR 1 batch ảnh ô (numpy, cùng loại cột) bằng EasyOCR, trả về text +
        confidence mỗi ảnh. Tự pad ảnh về cùng kích thước (không resize méo),
        tách ảnh kích thước bất thường ra OCR riêng, và chia batch lớn thành
        nhiều lô nhỏ (max_batch_size) để giữ RAM sử dụng có thể dự đoán trước.
        """
        if not cell_images:
            return []

        normal_idx, outlier_idx = _split_outliers(cell_images, max_outlier_area_ratio)

        def _run(indices: list[int]) -> dict[int, list]:
            """OCR các ảnh tại `indices` (chia lô max_batch_size), trả {chỉ số gốc: kết quả EasyOCR}."""
            if not indices:
                return {}
            out: dict[int, list] = {}
            for chunk_start in range(0, len(indices), max_batch_size):
                chunk = indices[chunk_start : chunk_start + max_batch_size]
                images = [cell_images[i] for i in chunk]
                padded = _pad_to_common_size(images)
                raw = _call_with_fallback(
                    lambda imgs: self.easyocr_reader.readtext_batched(
                        imgs,
                        allowlist=allowlist,
                        detail=1,
                        text_threshold=text_threshold,
                        low_text=low_text,
                        contrast_ths=contrast_ths,
                        adjust_contrast=adjust_contrast,
                    ),
                    padded,
                    "generic (STT/checkbox/CCCD/...)",
                )
                out.update(zip(chunk, raw))
            return out

        raw_by_index = _run(normal_idx)
        if outlier_idx:
            print(
                f"  [OcrEngine] {len(outlier_idx)} ảnh kích thước bất thường "
                f"(> {max_outlier_area_ratio:.0f}x median) tách khỏi batch chính "
                f"để tránh phình bộ nhớ khi pad — OCR riêng từng ảnh."
            )
            for i in outlier_idx:
                raw_by_index.update(_run([i]))

        results: list[CellOcrResult] = []
        for i in range(len(cell_images)):
            per_image = raw_by_index.get(i)
            if not per_image:
                results.append(CellOcrResult(text="", confidence=0.0))
                continue
            texts = [text for _, text, _ in per_image]
            confs = [conf for _, _, conf in per_image]
            # Ô có thể detect nhiều box (vd ngày bị tách dấu '/'); nối lại theo
            # thứ tự trả về, lấy confidence THẤP NHẤT làm confidence cả ô —
            # box yếu nhất quyết định độ tin cậy tổng thể của giá trị ghép.
            results.append(CellOcrResult(text=" ".join(texts), confidence=min(confs)))
        return results

    # ---- VietOCR: batch cho cột cần đọc tiếng Việt có dấu (Tên, Địa chỉ) ----

    def batch_read_vietnamese(
        self, line_images: list[Image.Image], max_batch_size: int = 64
    ) -> list[CellOcrResult]:
        """
        OCR 1 batch ảnh dòng (PIL RGB) bằng VietOCR, chia nhỏ theo
        max_batch_size để RAM sử dụng dự đoán được. Trả về confidence=0.0 cho
        mọi ảnh nếu VietOCR không khởi động được lúc __init__.
        """
        if not line_images:
            return []
        predictor = self.viet_predictor
        if predictor is None:
            return [CellOcrResult(text="", confidence=0.0) for _ in line_images]

        def _call(imgs: list[Image.Image]) -> list[tuple[str, float]]:
            """Gọi VietOCR predict_batch() cho 1 lô ảnh, trả list (text, prob)."""
            # predict_batch trả kiểu khác nhau tuỳ return_prob (thư viện không
            # khai báo overload) — ta luôn gọi return_prob=True nên ép kiểu
            # tường minh.
            #
            # torch.no_grad() BẮT BUỘC ở đây: thư viện vietocr (Predictor.
            # predict_batch -> translate) KHÔNG tự bọc no_grad() nội bộ (khác
            # với easyocr đã tự làm) — mỗi lần gọi mà thiếu no_grad() sẽ giữ
            # lại toàn bộ đồ thị tính gradient dù chỉ suy luận (inference),
            # tích luỹ bộ nhớ THẬT SỰ bị tham chiếu (không phải cache rảnh)
            # qua từng ảnh/trang cho tới khi tràn GPU — đã xác nhận thực tế:
            # torch.mps/cuda.empty_cache() KHÔNG giải phóng được bộ nhớ này
            # vì nó vẫn đang bị đồ thị gradient giữ tham chiếu, không phải do
            # chưa dọn cache.
            with torch.no_grad():
                raw = predictor.predict_batch(imgs, return_prob=True)
            texts, probs = cast(tuple[list[str], list[float]], raw)
            return list(zip(texts, probs))

        results: list[CellOcrResult] = []
        for chunk_start in range(0, len(line_images), max_batch_size):
            chunk = line_images[chunk_start : chunk_start + max_batch_size]
            pairs = _call_with_fallback(_call, chunk, "vietocr (Tên/Địa chỉ)")
            for pair in pairs:
                if pair is None:
                    results.append(CellOcrResult(text="", confidence=0.0))
                else:
                    t, p = pair
                    results.append(CellOcrResult(text=t, confidence=p))
        return results

    def detect_text_boxes(self, img_bgr: np.ndarray, **detect_kwargs):
        """
        Chỉ chạy bước detect (không nhận dạng chữ) của EasyOCR trên 1 ảnh,
        trả về các bounding box text — dùng khi cần tự gộp box theo dòng
        trước khi đưa từng dòng qua VietOCR.
        """
        return self.easyocr_reader.detect(img_bgr, **detect_kwargs)

    def batch_detect_lines(
        self,
        cell_images: list[np.ndarray],
        max_outlier_area_ratio: float = 5.0,
        max_batch_size: int = 32,
    ) -> list[list[tuple[int, int, int, int]]]:
        """
        Detect bounding box text theo batch cho nhiều ảnh ô cùng lúc (1 batch
        forward pass qua detector), CHƯA gộp theo dòng — cell_readers.py chịu
        trách nhiệm gộp dòng theo toạ độ Y trước khi đưa qua
        batch_read_vietnamese. Áp dụng cùng cơ chế tách ảnh bất thường + chia
        lô nhỏ như batch_read_generic để giữ RAM sử dụng dự đoán được.
        """
        if not cell_images:
            return []
        from easyocr.utils import reformat_input_batched

        normal_idx, outlier_idx = _split_outliers(cell_images, max_outlier_area_ratio)

        def _detect(imgs: list[np.ndarray]) -> list:
            """Chạy detector EasyOCR (không nhận dạng chữ) cho 1 lô ảnh đã pad cùng kích thước."""
            img_stack, _grey_stack = reformat_input_batched(imgs)
            horizontal_list_agg, _free_list_agg = self.easyocr_reader.detect(img_stack, reformat=False)
            return horizontal_list_agg

        def _run(indices: list[int]) -> dict[int, list]:
            """Detect box cho các ảnh tại `indices` (chia lô max_batch_size), trả {chỉ số gốc: list box}."""
            if not indices:
                return {}
            out: dict[int, list] = {}
            for chunk_start in range(0, len(indices), max_batch_size):
                chunk = indices[chunk_start : chunk_start + max_batch_size]
                images = [cell_images[i] for i in chunk]
                padded = _pad_to_common_size(images)
                boxes = _call_with_fallback(_detect, padded, "detect_lines (Tên/Địa chỉ)")
                out.update(zip(chunk, boxes))
            return out

        boxes_by_index = _run(normal_idx)
        if outlier_idx:
            print(
                f"  [OcrEngine] {len(outlier_idx)} ảnh kích thước bất thường "
                f"(> {max_outlier_area_ratio:.0f}x median) tách khỏi batch detect_lines chính."
            )
            for i in outlier_idx:
                boxes_by_index.update(_run([i]))

        return [boxes_by_index.get(i) or [] for i in range(len(cell_images))]


def _split_outliers(images: list[np.ndarray], ratio: float) -> tuple[list[int], list[int]]:
    """
    Tách chỉ số ảnh có kích thước bất thường (so với median cả batch) ra
    khỏi phần còn lại. Trả về (chỉ số bình thường, chỉ số outlier).
    """
    if len(images) <= 1:
        return list(range(len(images))), []

    areas = [img.shape[0] * img.shape[1] for img in images]
    median_area = float(np.median(areas))
    if median_area <= 0:
        return list(range(len(images))), []

    normal = [i for i, a in enumerate(areas) if a <= ratio * median_area]
    outliers = [i for i, a in enumerate(areas) if a > ratio * median_area]

    if not normal:
        return list(range(len(images))), []
    return normal, outliers


def _pad_to_common_size(images: list[np.ndarray]) -> list[np.ndarray]:
    """Đệm (không resize méo) danh sách ảnh về cùng kích thước lớn nhất trong batch."""
    max_h = max(img.shape[0] for img in images)
    max_w = max(img.shape[1] for img in images)

    padded = []
    for img in images:
        h, w = img.shape[:2]
        channels = 1 if img.ndim == 2 else img.shape[2]
        white: tuple[float, ...] = (255.0,) * channels
        padded_img = cv2.copyMakeBorder(
            img, 0, max_h - h, 0, max_w - w,
            cv2.BORDER_CONSTANT, value=white,
        )
        padded.append(padded_img)
    return padded
