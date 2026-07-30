"""Chuẩn hoá text OCR thô thành giá trị sạch — CHỈ chứa rule TỔNG QUÁT, áp
dụng đúng cho mọi khu vực (định dạng ngày, CCCD, tên người Việt, dân tộc,
ghi chú). KHÔNG chứa tên riêng địa phương (tỉnh/huyện/xã/KP/Ấp) — phần đó
thuộc regions/*.yaml (chưa xây dựng — xem Giai đoạn 3 trong roadmap).

Phần lớn logic port lại từ ConvertTool.py gốc (đã kiểm chứng đúng qua sản
xuất thực tế), sửa các bug phát hiện được trong lúc port — xem ghi chú tại
_NAME_LIST bên dưới.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

# ---------------------------------------------------------------------------
# Tiện ích chung
# ---------------------------------------------------------------------------

_VIET_DIACRITICS = "ÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ"
_VOWELS = set(
    "AĂÂEÊIOUÔƠƯYÁÀẢÃẠẮẰẲẴẶẤẦẨẪẬÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ".upper()
)
_VIET_TONES_SET = set(_VIET_DIACRITICS)

_JUNK_PREFIX = re.compile(r"^[\[\(/|;.\s]+")

# Từ khoá đơn vị hành chính cấp thôn/xóm — dùng chung trên cả nước (không
# phải tên riêng địa phương), đánh dấu điểm bắt đầu chắc chắn của địa chỉ
# thật. Dùng lookahead (?![A-Za-z]) thay vì \b cho KP/Ấp — "Kp3" (viết liền,
# không cách trước số) không có ranh giới từ giữa "P" và "3" (cả 2 đều chữ/
# số) nên \bKP\b sẽ KHÔNG khớp dù "Kp3" và "KP 3" cùng nghĩa (cùng lý do đã
# áp dụng cho _addr_admin_type trong address_cluster.py).
_ADDR_MARKER_WORDS = r"(?:Tổ|Ấp|Thôn|Xóm|Khu\s*phố|KP)(?![A-Za-z])"

# Số nhà thật luôn NGẮN: tối đa 1 chữ cái ASCII đứng trước + tối đa 4 chữ số
# + tối đa 1 chữ cái đứng sau, có thể lặp lại 1-2 lần nữa cách bởi dấu gạch
# chéo (VD "172/10M", "K2/52", "196/9A", "172/10/23"). Cố tình SIẾT chặt (so
# với 1 bản trước đó cho phép tới 15 ký tự số/chữ xen kẽ tuỳ ý) — bản lỏng
# hơn từng khớp NHẦM cả chuỗi rác dài như "Do11g1xal", "10000011111115",
# "170115" thành "số nhà hợp lệ" rồi giữ lại (xác nhận thực tế: khu vực Long
# Khánh 1 không có số nhà thật đứng trước "Tổ", nên MỌI chuỗi số/chữ đứng đó
# đều là rác). Số nhà thật hiếm khi dài quá 4 chữ số liền hoặc lẫn nhiều chữ
# cái xen kẽ — rác watermark thường dài hơn hoặc lẫn chữ/số lộn xộn hơn.
_HOUSE_NUM_RE = r"[A-Za-z]?\d{1,4}[A-Za-z]?(?:/[A-Za-z0-9]{1,4}){0,2}"

# ĐIỂM NEO để cắt rác đầu chuỗi: thay vì liệt kê MỌI biến thể rác có thể xuất
# hiện (watermark mờ trên bản scan bị OCR đọc thành chữ ngẫu nhiên — "mongnal",
# "wongsai", "compongnal"... không bao giờ liệt kê hết), tìm vị trí bắt đầu
# ĐẦU TIÊN của 1 địa chỉ THẬT: "Số nhà ..." hoặc 1 từ khoá đơn vị hành chính
# (Tổ/Ấp/KP/Khu phố), có thể có số nhà đứng ngay trước nó (chỉ cách nhau bởi
# dấu phẩy/khoảng trắng — nếu số nhà và từ khoá cách nhau bởi 1 đoạn văn bản
# khác, VD "<số nhà>, đường ABC, KP...", đoạn xen giữa đó sẽ bị cắt mất cùng
# rác — hạn chế đã biết, đổi lại xử lý đúng phần lớn thực tế: rác luôn là
# watermark ngẫu nhiên bám sát ngay trước địa chỉ thật, không có đoạn hợp lệ
# xen giữa).
_REAL_ADDR_START_RE = re.compile(
    rf"(?:(?:^|(?<=[\s\"'(\[])){_HOUSE_NUM_RE}\s*,?\s*)?(?:S[ôố]\s*nh[àa]|{_ADDR_MARKER_WORDS})",
    re.IGNORECASE,
)
# (?:^|(?<=[\s"'(\[])) trước _HOUSE_NUM_RE: bắt buộc "số nhà" chỉ được coi là
# hợp lệ nếu đứng ngay đầu chuỗi hoặc ngay sau khoảng trắng/dấu ngoặc/nháy —
# không cho phép khớp GIỮA CHỪNG 1 dãy số rác dài hơn (VD rác
# "0301120020111120013" đứng liền trước "Số nhà 172/10M" — nếu không có ràng
# buộc này, regex có thể "cắt vừa đủ" 1 đoạn cuối của dãy rác đó để nó khớp
# dạng số nhà rồi dừng ngay trước "Số nhà" thật, để sót lại phần đầu dãy
# rác). Chấp nhận thêm dấu ngoặc/nháy (OCR hay lẫn "172/10/2" vào giữa 1 cặp
# nháy kép do đọc nhầm nét mực) bên cạnh khoảng trắng thuần.

# Địa chỉ thật trong biểu mẫu này luôn có cấu trúc nhiều đoạn ngăn cách bởi
# dấu phẩy (VD "..., KP..., Phường..., Tỉnh..."). Một ô sau khi làm sạch mà
# không còn dấu phẩy VÀ không chứa từ khoá địa chỉ nào — chỉ còn 1 cụm từ
# trơ trọi — hầu như luôn là ô THẬT SỰ TRỐNG mà OCR bịa chữ từ watermark/vệt
# mực mờ trên bản scan (VD "2019 N81"), không phải rác đứng trước dữ liệu
# thật. Coi là rỗng thay vì giữ lại cụm từ vô nghĩa đó.
_HAS_ADDR_MARKER = re.compile(_ADDR_MARKER_WORDS, re.IGNORECASE)


def _viet_base(s: str) -> str:
    """Chuyển về dạng không dấu, uppercase. VD: NGUYỄN → NGUYEN."""
    s = s.upper().replace("Đ", "D").replace("đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def clean_text(text: str) -> str:
    """
    Xoá rác ở đầu chuỗi địa chỉ do OCR đọc nhầm watermark/vệt mực mờ trên bản
    scan. Thay vì liệt kê từng biến thể rác (blacklist không bao giờ đủ vì
    rác là watermark gần như ngẫu nhiên), tìm vị trí bắt đầu ĐẦU TIÊN của 1
    địa chỉ thật (_REAL_ADDR_START_RE) và cắt bỏ mọi thứ đứng trước nó — chỉ
    cần biết địa chỉ thật bắt đầu ra sao, không cần biết rác trông thế nào.
    """
    text = _JUNK_PREFIX.sub("", text.strip())
    text = re.sub(r"^[^a-zA-Z0-9À-ɏḀ-ỿ]+", "", text)
    text = text.strip()

    m = _REAL_ADDR_START_RE.search(text)
    if m:
        text = text[m.start():]
    elif "," not in text and not _HAS_ADDR_MARKER.search(text):
        # Không tìm được điểm bắt đầu địa chỉ hợp lệ nào, và cũng không còn
        # dấu hiệu gì khác của 1 địa chỉ thật — coi là ô trống/rác hoàn toàn.
        return ""

    return text.strip()


def looks_like_clean_address(text: str) -> bool:
    """
    True nếu text bắt đầu ĐÚNG bằng 1 địa chỉ thật (Số nhà/Tổ/Ấp/KP/Khu phố)
    — tức KHÔNG còn ký tự rác nào đứng trước sau khi qua clean_text(). Dùng
    ở cell_readers.py để chỉ tô vàng khi rác THẬT SỰ CÒN SÓT lại sau khi làm
    sạch, không tô chỉ vì có cắt bớt gì đó — cắt sạch hoàn toàn không đáng
    cảnh báo (tô tràn lan khi rác đã bị loại đúng sẽ khiến người xem hiểu
    nhầm chất lượng file kém hơn thực tế). Ô rỗng coi là "sạch" (rỗng có thể
    hợp lệ, không phải rác).
    """
    if not text:
        return True
    return _REAL_ADDR_START_RE.match(text) is not None


# ---------------------------------------------------------------------------
# Họ và tên
# ---------------------------------------------------------------------------
# Danh sách họ/đệm/tên tiếng Việt phổ biến, dùng làm vocab tra cứu không dấu.
#
# BUG ĐÃ SỬA so với bản gốc: bản gốc thiếu dấu phẩy ở 3 chỗ, khiến Python nối
# ngầm 2 chuỗi liền kề thành 1 token rác — đã xác nhận bằng cách chạy thử
# đúng đoạn code gốc trước khi port:
#   'ĐÔNG' + 'KIM'  -> 'ĐÔNGKIM'  (đã biết trước khi viết module này)
#   'NHƯ'  + 'HÙNG' -> 'NHƯHÙNG'  (phát hiện thêm khi soát lại)
#   'HUY'  + 'BẠCH' -> 'HUYBẠCH'  (phát hiện thêm khi soát lại)
# Cả 3 khiến 6 tên đúng (ĐÔNG, KIM, NHƯ, HÙNG, HUY, BẠCH) không được nạp vào
# từ điển, và từ điển chứa 3 token rác không tồn tại. Đã thêm dấu phẩy đúng.
_NAME_LIST = [
    # Họ
    "NGUYỄN", "TRẦN", "LÊ", "PHẠM", "HUỲNH", "HOÀNG", "PHAN",
    "VŨ", "VÕ", "BÙI", "ĐỖ", "HỒ", "NGÔ", "DƯƠNG", "LÝ",
    "ĐINH", "TRỊNH", "ĐOÀN", "THÁI", "TRƯƠNG", "CHÂU",
    "TẠ", "THẠCH", "TỐNG", "TIÊU", "LA", "LƯƠNG", "LIÊU",
    "CHẾ", "HỨA", "THỚI", "MÃ", "TÔ", "HÀ",
    # Đệm
    "THỊ", "VĂN", "HỮU", "ĐỨC", "MINH", "THANH", "QUANG",
    "XUÂN", "THÀNH", "CÔNG", "TIẾN", "HẢI", "BÍCH", "ĐÔNG",
    "KIM", "NGỌC", "HỒNG", "THIÊN", "PHÚC", "TRUNG",
    "TÂM", "ĐÌNH", "NHẬT", "HOÀI", "BẢO", "VĨ", "GIA", "NHƯ",
    # Tên
    "HÙNG", "DŨNG", "TUẤN", "CƯỜNG", "HIẾU", "KHOA",
    "KHÔI", "KHANG", "LINH", "LAN", "HƯƠNG",
    "NGÂN", "NGA", "NHUNG", "THÚY", "TRANG", "TRINH",
    "YẾN", "UYÊN", "LOAN", "BÌNH", "DIỄM", "GIANG",
    "HẠNH", "HẰNG", "HIỀN", "HUYỀN", "KHÁNH", "KIỀU",
    "NHÀN", "PHƯỢNG", "PHƯỚC", "QUYÊN", "THẢO", "THỦY",
    "TUYẾT", "OANH", "NGUYỆT", "MỸ", "HÀ", "DUYÊN",
    "ÁNH", "BÔNG", "CÚC", "ĐÀO", "ĐỒNG", "HẬU",
    "NGHĨA", "NHÂN", "PHONG", "PHÚ", "QUYẾT", "SƠN",
    "THẮNG", "THIỆN", "TOÀN", "VINH", "VIỆT", "TÙNG",
    "QUỐC", "NHI", "DIỆU", "CẨM", "ÂN", "HUY",
    "BẠCH", "HÀO", "KỲ", "LÂM", "LƯỢNG", "NAM", "NHƯ", "TRỰC",
    "NGƯNG", "TẾ", "MƠ", "ƠN", "LẠC", "TÍNH", "KẾ", "HỆN", "HẸN",
    "QUỲNH", "SAN", "SANG", "NA", "Ý", "THOA", "TỴ",
]

VIET_NAME_VOCAB: dict[str, str] = {}
for _w in _NAME_LIST:
    _b = _viet_base(_w)
    if _b not in VIET_NAME_VOCAB:
        VIET_NAME_VOCAB[_b] = _w
VIET_NAME_CORRECT = set(VIET_NAME_VOCAB.values())

_FIX_NAME_PATTERNS = [
    # Ký tự rác J trước chữ hoa
    (re.compile(r"\bJ([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ])"), r"\1"),
    (re.compile(r"\bMAIL\b"), "MAI"),
    (re.compile(r"\bDÈO\b"), "DẼO"),
    (re.compile(r"\bDỀO\b"), "DẼO"),
    # Tiền tố rác đầu dòng
    (re.compile(r"^\d+\s*"), ""),
    (re.compile(r"^DO\s+"), ""),
    (re.compile(r"^VÀ\s+"), ""),
    # Họ MÃ bị scan thành MA/MÀ
    (re.compile(r"^MÀ\b"), "MÃ"),
    (re.compile(r"^MÁ\b"), "MÃ"),
    # Họ bị mất dấu / đọc sai
    (re.compile(r"^ĐĂNG\b"), "ĐẶNG"),
    (re.compile(r"^ĐẢNG\b"), "ĐẶNG"),
    (re.compile(r"\bNGUYEN\b"), "NGUYỄN"),
    (re.compile(r"^NGUYÊN\b"), "NGUYỄN"),
    (re.compile(r"\bPHAM\b"), "PHẠM"),
    (re.compile(r"^PHÂN\b"), "PHAN"),
    (re.compile(r"\bHIUỲNHI\b"), "HUỲNH"),
    (re.compile(r"\bHUỲNI\b"), "HUỲNH"),
    (re.compile(r"^HUYNH\b"), "HUỲNH"),
    (re.compile(r"\bHUYNH\b"), "HUỲNH"),
    (re.compile(r"\bHÙYNH\b"), "HUỲNH"),
    (re.compile(r"\bPHUỲNH\b"), "HUỲNH"),
    (re.compile(r"^TRIÊU\b"), "RIÊU"),
    (re.compile(r"\bGIAN\b"), "GIA"),
    (re.compile(r"\bHỪU\b"), "HỮU"),
    # VÕ/VŨ bị OCR sai dấu
    (re.compile(r"\bVÔ\b"), "VÕ"),
    (re.compile(r"\bVÒ\b"), "VÕ"),
    (re.compile(r"\bVỒ\b"), "VÕ"),
    (re.compile(r"\bVỖ\b"), "VÕ"),
    (re.compile(r"\bVÙ\b"), "VŨ"),
    (re.compile(r"\bTỔNG\b"), "TỐNG"),
    (re.compile(r"\bMÀ\b"), "MÃ"),
    # Từ đệm / tên bị đọc sai
    (re.compile(r"\bQUÓC\b"), "QUỐC"),
    (re.compile(r"\bQUOC\b"), "QUỐC"),
    (re.compile(r"\bVIÉT\b"), "VIỆT"),
    (re.compile(r"\bHONG\b"), "HỒNG"),
    (re.compile(r"\bPHÒNG\b"), "HỒNG"),
    (re.compile(r"\bTHAO\b"), "THẢO"),
    (re.compile(r"\bANII\b"), "ANH"),
    (re.compile(r"\bANHI\b"), "ANH"),
    (re.compile(r"\bAMI\b"), "ANH"),
    (re.compile(r"\bBANH\b"), "ANH"),
    # QUỲNH bị garble
    (re.compile(r"\bIVNH\b"), "QUỲNH"),
    (re.compile(r"\bIIY\s+VNI\b"), "QUỲNH"),
    (re.compile(r"\bOLIYNHS\b"), "QUỲNH"),
    (re.compile(r"\bQU[ỲỴỶỸ]NH\b"), "QUỲNH"),
    (re.compile(r"\bHOU[ỲỴỶỸ]NH\b"), "QUỲNH"),
    # Token rác ≥5 ký tự ASCII thuần đứng trước 1 từ có dấu tiếng Việt
    # (SỬA so với bản gốc: bản gốc dùng r'^[A-Z]{5,} (?=\S*[diacritics])' —
    # "[diacritics]" là ký tự lớp regex bị lỗi (khớp literal các ký tự
    # d,i,a,c,r,t,s chứ không phải "có dấu"), thay bằng lớp ký tự dấu Việt
    # thật — đúng tinh thần các pattern khác trong cùng danh sách này.)
    (re.compile(rf"^[A-Z]{{5,}} (?=\S*[{_VIET_DIACRITICS}])"), ""),
    (re.compile(r"\bDÙNG\b"), "DŨNG"),
    (re.compile(r"\bHUNG\b"), "HƯNG"),
    (re.compile(r"\bDOÀN\b"), "DOÃN"),
    (re.compile(r"\bHOAN\b"), "HOA"),
    (re.compile(r"\bTHẨM\b"), "THẮM"),
    (re.compile(r"\bLOANS\b"), "LOAN"),
    (re.compile(r"\bILOAN\b"), "LOAN"),
    (re.compile(r"\bLOANH\b"), "OANH"),
    (re.compile(r"\bOANHS\b"), "OANH"),
    (re.compile(r"\bMINHS\b"), "MINH"),
    (re.compile(r"\bNAME\b"), "NAM"),
    (re.compile(r"\bNAMI\b"), "NAM"),
    (re.compile(r"\bHOAT\b"), "HOA"),
    (re.compile(r"\bNGAI\b"), "NGA"),
    (re.compile(r"\bANI\b"), "AN"),
    (re.compile(r"\bLAMI\b"), "LAM"),
    (re.compile(r"\bLANH\b"), "LAN"),
    (re.compile(r"\bTH!\B"), "THỊ"),
    (re.compile(r"\bTH!([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐ])"), r"THỊ \1"),
    (re.compile(r"\bHỊ\b"), "THỊ"),
    (re.compile(r"\bIONG\b"), "HỒNG"),
    (re.compile(r"\bTHỚL\b"), "THỚI"),
    (re.compile(r"\bVÁN\b"), "VĂN"),
    (re.compile(r"\bNỪA\b"), "NỮA"),
    (re.compile(r"\bNGÀY\b"), "NGÀ"),
    (re.compile(r"\bNHÀNH\b"), "NHÀN"),
    (re.compile(r"\bĐÀNH\b"), "ĐÀN"),
    (re.compile(r"\bNGOÀN\b"), "NGOÃN"),
    (re.compile(r"\bRỒ\b"), "RÕ"),
    (re.compile(r"\bSỀ\b"), "SẼ"),
    (re.compile(r"\bĐỆP\b"), "ĐẸP"),
    (re.compile(r"\bTRẤNG\b"), "TRÁNG"),
    (re.compile(r"\bHUYÊN\b"), "HUYỀN"),
    (re.compile(r"\bVŨNG\b"), "VỮNG"),
    (re.compile(r"\bKIỄU\b"), "KIỀU"),
    (re.compile(r"\bTY\b"), "TỴ"),
    (re.compile(r"\bSON\b"), "SƠN"),
    (re.compile(r"\bSÓN\b"), "SƠN"),
    (re.compile(r"\bBAO\b"), "BẢO"),
    (re.compile(r"\bMỲ\b"), "MỸ"),
    (re.compile(r"\bHẮNG\b"), "HẰNG"),
    (re.compile(r"\bINGUNG\b"), "NGƯNG"),
    (re.compile(r"\bVÌ\b"), "VĨ"),
    (re.compile(r"\bHỆN\b"), "HẸN"),
    (re.compile(r"\bVỀ\b"), "VẼ"),
    (re.compile(r"\bĐOÀNG\b"), "ĐOÀN"),
    # THỊ bị OCR đọc Ị → L
    (re.compile(r"\bTHL\b"), "THỊ"),
    (re.compile(r"\bTHL([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ])"), r"THỊ \1"),
    (re.compile(r"(?<=\S )\bHI\b"), "THỊ"),
    # Phụ âm đầu bị nhầm
    (re.compile(r"\bPHỨA\b"), "HỨA"),
    (re.compile(r"\bPHỒ\b"), "HỒ"),
    (re.compile(r"\bPIẠM\b"), "PHẠM"),
    (re.compile(r"\bTI\]"), "THỊ"),
    (re.compile(r"\bTIJ\b"), "THỊ"),
    (re.compile(r"\bTIỊ\b"), "THỊ"),
    (re.compile(r"\bNÇ\b"), "NG"),
    (re.compile(r"\bII\b"), "H"),
    # Cụm từ bị gộp / đọc sai
    (re.compile(r"\bMINIITTÂM\b"), "MINH TÂM"),
    (re.compile(r"\bMINIITÂM\b"), "MINH TÂM"),
    (re.compile(r"\bMINIIT\b"), "MINH"),
    (re.compile(r"\bHẢLLÝ\b"), "HẢI LÝ"),
    (re.compile(r"\bHẢILÝ\b"), "HẢI LÝ"),
    (re.compile(r"\bTIÀNI\b"), "THÀNH"),
    (re.compile(r"\bINHUNG\b"), "NHUNG"),
    (re.compile(r"\[(\w)"), r"\1"),
    # Mũ bị mất
    (re.compile(r"UÁN\b"), "UẤN"),
    (re.compile(r"\bYÉN\b"), "YẾN"),
    (re.compile(r"NGUYÉN\b"), "NGUYÊN"),
    (re.compile(r"\bNGUYỂN\b"), "NGUYỄN"),
    (re.compile(r"\bSẤNG\b"), "SÁNG"),
    (re.compile(r"\bSẤU\b"), "SÁU"),
    (re.compile(r"\bLẤNG\b"), "LÁNG"),
    (re.compile(r"\bHỮA\b"), "HỨA"),
    (re.compile(r"\bHưA\b"), "HỨA"),
    (re.compile(r"\bHIỀU\b"), "HIẾU"),
    (re.compile(r"\bNHÓNG\b"), "NHÔNG"),
    (re.compile(r"\bANHA\b"), "ANH"),
    (re.compile(r"\bTHOANG\b"), "THOA"),
]

_NAME_JUNK_TOKENS = {"VNI"}
_TITLE_WORDS = {"THỊ", "VĂN", "HỮU"}
_TRAILING_PARTICLES = {"THỊ", "VĂN"}


def clean_name(text: str, vietocr_mode: bool = False) -> str:
    """Chuẩn hoá Họ và tên: sửa lỗi OCR phổ biến (regex) + tra vocab tên Việt
    không dấu + loại bỏ fragment rác cuối tên.

    vietocr_mode=True: bỏ qua bước tra vocab (VietOCR đã cho kết quả tiếng
    Việt có dấu đáng tin hơn EasyOCR nên không cần "sửa" theo từ điển).
    """
    if not text:
        return text

    text = text.strip().upper()
    for pattern, replacement in _FIX_NAME_PATTERNS:
        text = pattern.sub(replacement, text)

    if not vietocr_mode:
        words = text.split()
        result = []
        for word in words:
            w_upper = word.upper()
            if w_upper in VIET_NAME_CORRECT:
                result.append(w_upper)
            else:
                base = _viet_base(word)
                correct = VIET_NAME_VOCAB.get(base)
                result.append(correct if correct else w_upper)
        text = " ".join(result)

    text = " ".join(w for w in text.split() if not re.search(r"\d", w) and w.upper() not in _NAME_JUNK_TOKENS)

    # Từ đệm lặp ở cuối: HUỲNH THỊ MƯỜI THỊ → HUỲNH THỊ MƯỜI
    words = text.split()
    if len(words) >= 3 and words[-1] in _TITLE_WORDS and words[-1] in words[:-1]:
        text = " ".join(words[:-1])

    # THỊ/VĂN thừa cuối tên 4 từ
    words = text.split()
    if len(words) == 4 and words[-1].upper() in _TRAILING_PARTICLES:
        text = " ".join(words[:-1])

    # TẾ ở cuối tên ≥4 từ (giữ nếu tên 3 từ)
    words = text.split()
    if len(words) >= 4:
        text = " ".join(w for i, w in enumerate(words) if w.upper() != "TẾ" or i < 3)

    # Fragment thuần phụ âm cuối (TH, NH, NG...) khi ≥3 từ
    words = text.split()
    if len(words) >= 3:
        last = words[-1].upper()
        if not any(c in _VOWELS for c in last) and len(last) <= 3:
            text = " ".join(words[:-1])

    # Ký tự đơn không dấu Việt cuối tên ≥4 từ (bảo toàn tên Ý, Â, Ơ...)
    words = text.split()
    if len(words) >= 4 and len(words[-1]) == 1:
        last_up = words[-1].upper()
        if not any(c in _VIET_TONES_SET for c in last_up):
            text = " ".join(words[:-1])

    # Ký tự đơn ASCII không dấu cuối tên ≥3 từ
    words = text.split()
    if len(words) >= 3 and len(words[-1]) == 1:
        last_up = words[-1].upper()
        if not any(c in _VIET_TONES_SET for c in last_up) and last_up.isalpha():
            text = " ".join(words[:-1])

    # THỊ/VĂN lặp ở vị trí >1 khi vị trí 1 đã có marker giới tính
    words = text.split()
    if len(words) >= 4 and words[1].upper() in ("THỊ", "VĂN"):
        marker = words[1].upper()
        filtered = words[:2] + [w for w in words[2:] if w.upper() != marker]
        if len(filtered) < len(words):
            text = " ".join(filtered)

    return text.strip()


# ---------------------------------------------------------------------------
# Ngày tháng năm sinh
# ---------------------------------------------------------------------------


def _fix_date_parts(text: str) -> str:
    """Sửa lỗi OCR thường gặp trong ngày tháng: ngày > 31 ("118"→"18"),
    năm 3 chữ số ("983"→"1983"), thiếu '/' giữa tháng và năm."""
    parts = text.split("/")
    if len(parts) == 2:
        m = re.match(r"^(\d{1,2})((?:19|20)\d{2})$", parts[1])
        if m:
            parts = [parts[0], m.group(1), m.group(2)]

    if len(parts) != 3:
        return text

    day, month, year = parts

    if len(day) == 3 and day.startswith("1"):
        try:
            if int(day) > 31:
                day = day[1:]
        except ValueError:
            pass

    if len(year) == 3 and year.startswith("9"):
        year = "1" + year

    try:
        d, mo, y = int(day), int(month), int(year)
        if 1 <= d <= 31 and 1 <= mo <= 12 and 1900 <= y <= 2010:
            return f"{day}/{month}/{year}"
    except ValueError:
        pass
    return text


def clean_date(text: str) -> str:
    """Chuẩn hoá ngày sinh: O→0, I/l→1, mọi dạng separator → '/'."""
    if not text:
        return ""
    text = re.sub(r"[Oo]", "0", text)
    text = re.sub(r"[Il]", "1", text)
    text = re.sub(r"[-–—.\s]+", "/", text.strip())
    text = re.sub(r"[^0-9/]", "", text)
    text = re.sub(r"/+", "/", text).strip("/")
    return _fix_date_parts(text)


# ---------------------------------------------------------------------------
# Checkbox
# ---------------------------------------------------------------------------


def clean_checkbox(text: str) -> str:
    """x/X → 'X', mọi giá trị khác → '' (rỗng = không tick)."""
    t = re.sub(r"^[\[(/|;.\s,]+", "", text.strip()).strip().lower()
    return "X" if t == "x" else ""


# ---------------------------------------------------------------------------
# CCCD
# ---------------------------------------------------------------------------

_CCCD_CHAR_MAP = {
    "O": "0", "o": "0", "J": "0",
    "l": "1", "I": "1", "i": "1",
    "/": "1", "|": "1", "]": "1", "[": "1",
    "Z": "2", "S": "5", "B": "8",
}
_CCCD_PATTERN = re.compile(r"^(\d{2,4})([x1]{4,8})(\d{1,4})$")


def clean_cccd(text: str) -> str:
    """Làm sạch CCCD: chuẩn hoá ký tự OCR sai, trim về ≤12 ký tự (digit + x)."""
    if not text:
        return ""

    # Xoá chữ tiếng Việt bị lẫn từ cột Dân tộc (vd: '/Kinh')
    text = re.sub(r"[\s/]+[A-Za-zÀ-ɏḀ-ỿ]{3,}$", "", text)

    result = []
    for ch in text:
        if ch.lower() == "x":
            result.append("x")
        elif ch in _CCCD_CHAR_MAP:
            result.append(_CCCD_CHAR_MAP[ch])
        else:
            result.append(ch)

    text = "".join(result).replace(" ", "")
    text = re.sub(r"[^\dxX]", "", text)

    # OCR đọc nhầm đường viền → '1' thừa trước mã tỉnh
    if text and text[0] == "1" and text[1:2] == "0":
        text = text[1:]

    if len(text) > 12:
        if text.startswith("000") and text[3:4].isdigit():
            text = text[1:]
        if len(text) > 12:
            text = text[:12] if text[0] == "0" else text[-12:]

    return text.strip()


def normalize_cccd_pattern(text: str) -> str:
    """Sửa block ẩn CCCD: '1' lẫn trong x → chuẩn hoá về 'x', thiếu x → bổ sung."""
    if len(text) == 12 and text[:3].isdigit():
        prefix, middle, suffix = text[:3], text[3:9], text[9:12]
        if sum(1 for c in middle if c in "xX1") >= 5:
            return prefix + "x" * 6 + suffix

    if len(text) == 12 and re.match(r"^\d+x+\d+$", text):
        return text

    m = _CCCD_PATTERN.match(text)
    if not m:
        return text

    prefix, middle, suffix = m.group(1), m.group(2), m.group(3)
    if "1" in middle and "x" in middle:
        middle = "x" * len(middle)

    result = prefix + middle + suffix
    if len(result) == 11 and len(middle) < 6:
        middle = "x" * (len(middle) + 1)
        result = prefix + middle + suffix

    return result


# ---------------------------------------------------------------------------
# Dân tộc
# ---------------------------------------------------------------------------

_DAN_TOC_FIXES = [
    (r"\bKin[lh]i?\b", "Kinh"),
    (r"\bKính\b", "Kinh"),
    (r"\bKinh[:.,]+", "Kinh"),
    (r"\bKinh\s+\d+", "Kinh"),
    (r"\bMuờng\b", "Mường"),
    (r"\bMườ\s+ng\b", "Mường"),
    (r"\bMuờ\s+ng\b", "Mường"),
    (r"\bMuò\s+ng\b", "Mường"),
    (r"\bMuong\b", "Mường"),
    (r"\bZt\s+Mườ?\b", "Mường"),
    (r"\bTay\b", "Tày"),
    (r"Tà[\"'`]+", "Tày"),
    (r"\bNung\b", "Nùng"),
    (r"\bKhm\s*[ck]r\b", "Khmer"),
    (r"\bKhme\s+r\b", "Khmer"),
]

_ETHNIC_MAP = {
    "KINH": "Kinh", "KING": "Kinh", "KNH": "Kinh", "KICH": "Kinh",
    "KHMER": "Khmer", "KMER": "Khmer",
    "TAY": "Tày", "TÀY": "Tày",
    "THAI": "Thái", "THÁI": "Thái",
    "MUONG": "Mường", "MƯỜNG": "Mường",
    "HOA": "Hoa",
    "NUN": "Nùng", "NUNG": "Nùng", "NÙNG": "Nùng",
    "HMONG": "H'Mông", "MONG": "H'Mông", "MÔNG": "H'Mông",
    "DAO": "Dao", "GIA RAI": "Gia Rai", "GIARAI": "Gia Rai",
    "EDE": "Ê Đê", "ÊĐÊ": "Ê Đê",
    "BAHNAR": "Ba Na", "BANA": "Ba Na", "BA NA": "Ba Na",
    "CHAM": "Chăm", "CHĂM": "Chăm",
    "XTIENG": "Xtiêng", "STIENG": "Xtiêng",
    "MNONG": "Mnông", "MNÔNG": "Mnông",
}

# Tập tên dân tộc HỢP LỆ (giá trị chuẩn sau khi clean_ethnic() xử lý xong) —
# dùng ở cell_readers.py để đánh dấu (tô vàng) ô Dân tộc không khớp bất kỳ
# tên nào trong danh sách này, độc lập với confidence OCR (rác không
# fuzzy-match được vẫn có thể có confidence cao nếu ảnh scan rõ nét).
VALID_ETHNIC_NAMES = set(_ETHNIC_MAP.values())


def clean_ethnic(text: str) -> str:
    """Chuẩn hoá Dân tộc: regex sửa lỗi phổ biến → bảng tra chính xác →
    fuzzy match (SequenceMatcher, cutoff 0.75) nếu không khớp chính xác."""
    if not text:
        return text
    text = text.strip()

    for pattern, replacement in _DAN_TOC_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+\d+$", "", text)  # số tràn từ cột địa chỉ
    text = text.strip()

    key = unicodedata.normalize("NFC", text).upper()
    if key in _ETHNIC_MAP:
        return _ETHNIC_MAP[key]

    matches = difflib.get_close_matches(key, _ETHNIC_MAP.keys(), n=1, cutoff=0.75)
    if matches:
        return _ETHNIC_MAP[matches[0]]

    return text


# ---------------------------------------------------------------------------
# Ghi chú
# ---------------------------------------------------------------------------

_KNOWN_GHI_CHU = [
    "Bỏ phiếu ở nơi khác",
    "Chuyển khu vực bỏ phiếu",
    "Bỏ phiếu ở nơi thường trú/tạm trú",
    "Cử tri không cư trú ở địa phương",
]


def clean_ghi_chu(text: str) -> str:
    """So khớp mờ (fuzzy, không dấu) với danh sách cụm ghi chú đã biết —
    khớp ≥65% thì trả về dạng chuẩn, không khớp thì giữ nguyên kết quả OCR."""
    text = clean_text(re.sub(r"[\[\]|]", "", text)).strip()
    if not text:
        return ""
    text_base = re.sub(r"\s+", "", _viet_base(text))
    for phrase in _KNOWN_GHI_CHU:
        phrase_base = re.sub(r"\s+", "", _viet_base(phrase))
        if difflib.SequenceMatcher(None, text_base, phrase_base).ratio() >= 0.65:
            return phrase
    return text
