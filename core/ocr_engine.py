"""
    Wrap EasyOCR/VietOCR, chịu trách nhiệm batch hoá lệnh gọi OCR theo cột/trang.

    Không chứa logic cleaning/regex theo loại ô (STT, ngày, CCCD...) — đó là việc
    của cell_readers.py và text_cleaning.py. Module này chỉ biết "OCR một batch
    ảnh, trả về text + confidence", không biết ô đó thuộc cột nào.

    Cơ sở batch hoá (đã xác minh bằng cách đọc source thật của 2 thư viện,
    không suy đoán):
    - EasyOCR.readtext_batched(): gọi model detector MỘT LẦN cho toàn bộ batch
    (self.detect(img, ...) nhận mảng đã stack) — batch forward pass thật.
    Yêu cầu mọi ảnh trong batch cùng kích thước, nên phải pad trước khi gọi.
    - VietOCR Predictor.predict_batch(): tự động gom ảnh theo bucket cùng chiều
    rộng sau resize, forward pass theo từng bucket — không cần ảnh cùng size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass
class CellOcrResult:
    text: str
    confidence: float


def _detect_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class OcrEngine:
    """
        Nạp EasyOCR + VietOCR một lần, cung cấp OCR theo batch.

        Khởi tạo 1 instance duy nhất cho cả pipeline (nạp model 1 lần, không nạp
        lại mỗi trang) — quan trọng cho tốc độ và cho multiprocessing sau này
        (mỗi tiến trình con nạp 1 OcrEngine riêng, xem Giai đoạn 2 trong roadmap).
    """

    def __init__(self, langs: list[str] | None = None):
        import easyocr

        self.device = _detect_device()
        use_gpu = self.device in ("mps", "cuda")
        print(f"  EasyOCR device: {self.device}")
        self.easyocr_reader = easyocr.Reader(langs or ["vi", "en"], gpu=use_gpu, verbose=False)

        self.viet_predictor = self._init_vietocr(self.device)

    @staticmethod
    def _init_vietocr(device: str):
        try:
            from vietocr.tool.predictor import Predictor
            from vietocr.tool.config import Cfg

            config = Cfg.load_config_from_name("vgg_transformer")
            config["device"] = device
            config["predictor"]["beamsearch"] = False
            print(f"  VietOCR device: {device}")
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
    ) -> list[CellOcrResult]:
        """
            OCR một batch ảnh ô (numpy, cùng loại cột) bằng EasyOCR.

            Ảnh không cần cùng kích thước đầu vào — tự pad (không resize méo) về
            kích thước lớn nhất trong batch, vì stretch-resize làm méo chữ số/
            ký tự nhỏ (STT, CCCD) và giảm độ chính xác.

            text_threshold/low_text/contrast_ths/adjust_contrast: tham số gốc
            của EasyOCR — giá trị mặc định ở đây TRÙNG với mặc định thư viện
            (an toàn cho các cột đã dùng ổn định như STT/ngày/CCCD/dân tộc).
            Cột checkbox cần ngưỡng THẤP HƠN NHIỀU (xem read_checkbox_column
            trong cell_readers.py) vì dấu X mờ/nhỏ — bản gốc dùng
            text_threshold=0.2, low_text=0.1 chuyên cho checkbox, khác hẳn
            mặc định 0.7/0.4 dùng cho các cột còn lại.
        """
        if not cell_images:
            return []

        padded = _pad_to_common_size(cell_images)
        raw_results = self.easyocr_reader.readtext_batched(
            padded,
            allowlist=allowlist,
            detail=1,
            text_threshold=text_threshold,
            low_text=low_text,
            contrast_ths=contrast_ths,
            adjust_contrast=adjust_contrast,
        )

        results: list[CellOcrResult] = []
        for per_image in raw_results:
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

    def batch_read_vietnamese(self, line_images: list[Image.Image]) -> list[CellOcrResult]:
        """
            OCR một batch ảnh dòng (PIL RGB) bằng VietOCR.

            Fallback: nếu VietOCR không khởi động được lúc __init__, trả về
            confidence=0.0 cho mọi ảnh — cell_readers.py chịu trách nhiệm fallback
            sang batch_read_generic (EasyOCR) khi gặp confidence=0.0 kiểu này.
        """
        if not line_images:
            return []
        if self.viet_predictor is None:
            return [CellOcrResult(text="", confidence=0.0) for _ in line_images]

        # predict_batch trả kiểu khác nhau tuỳ return_prob (thư viện không khai
        # báo overload) — ta luôn gọi return_prob=True nên ép kiểu tường minh.
        raw = self.viet_predictor.predict_batch(line_images, return_prob=True)
        texts, probs = cast(tuple[list[str], list[float]], raw)
        return [CellOcrResult(text=t, confidence=p) for t, p in zip(texts, probs)]

    def detect_text_boxes(self, img_bgr: np.ndarray, **detect_kwargs):
        """
            Chỉ chạy bước detect (không recognize) của EasyOCR trên MỘT ảnh.

            Dùng khi cần tự nhóm bounding box theo dòng trước khi đưa từng dòng
            qua VietOCR — trường hợp cột Tên/Địa chỉ có nhiều dòng trong 1 ô,
            giống pipeline hai tầng của bản gốc.
        """
        return self.easyocr_reader.detect(img_bgr, **detect_kwargs)

    def batch_detect_lines(self, cell_images: list[np.ndarray]) -> list[list[tuple[int, int, int, int]]]:
        """
            Detect text box theo batch cho NHIỀU ảnh ô cùng lúc (1 batch forward
            pass qua detector — xem ghi chú đầu file). Trả về list box (x1,x2,y1,y2)
            mỗi ảnh, CHƯA gộp theo dòng — cell_readers.py chịu trách nhiệm gộp dòng
            theo toạ độ Y trước khi đưa qua batch_read_vietnamese.

            Đã xác minh bằng cách chạy thật: detect() không tự nhận batch ảnh trực
            tiếp — phải qua reformat_input_batched() để stack ảnh trước, giống hệt
            cách readtext_batched() làm nội bộ.
        """
        if not cell_images:
            return []
        from easyocr.utils import reformat_input_batched

        padded = _pad_to_common_size(cell_images)
        img_stack, _grey_stack = reformat_input_batched(padded)
        horizontal_list_agg, _free_list_agg = self.easyocr_reader.detect(img_stack, reformat=False)
        return horizontal_list_agg


def _pad_to_common_size(images: list[np.ndarray]) -> list[np.ndarray]:
    """Pad (không resize méo) danh sách ảnh về cùng kích thước lớn nhất trong batch."""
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
