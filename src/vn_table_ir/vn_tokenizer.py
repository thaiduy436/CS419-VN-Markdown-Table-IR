"""Vietnamese Tokenizer, Compound Word Segmenter & Equivalence Classes (Quân — Chapter 2).

Features:
  1. Unicode NFC normalization & Markdown formatting cleanup.
  2. Preserves domain alphanumeric identifiers/codes (e.g., WP-660, M1, CS419, RON-95, QĐ-123).
  3. Fast deterministic Vietnamese Longest-Match Compound Word Segmentation (supports
     syllable vs compound comparison in Chapter 2, plus optional pyvi hook).
  4. Domain-oriented Equivalence Classes for Vietnamese table abbreviations & synonyms.
  5. Comprehensive Vietnamese Stopword list + query-question stopwords.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Vietnamese Stopwords (general functional words + question fillers)
# Note: Comparative/aggregation cues (lớn nhất, trên, dưới, tổng...) are parsed
# BEFORE stopword removal by QueryProcessor so numeric intent is preserved.
# ---------------------------------------------------------------------------
VIETNAMESE_STOPWORDS: Set[str] = {
    "và", "của", "là", "các", "có", "trong", "cho", "được", "để", "với",
    "một", "những", "này", "đó", "tại", "từ", "về", "như", "khi", "đã",
    "đang", "sẽ", "không", "hay", "hoặc", "nhưng", "mà", "thì", "vì",
    "nên", "nếu", "tuy", "rằng", "cũng", "đều", "chỉ", "rất", "quá",
    "nhiều", "ít", "hơn", "nhất", "lại", "còn", "vẫn", "đến", "tới",
    "vào", "ra", "lên", "xuống", "qua", "theo", "trên", "dưới", "giữa",
    "sau", "trước", "bằng", "do", "bởi", "cùng", "nhau", "mỗi", "mọi",
    "tất_cả", "toàn_bộ", "khác", "nào", "gì", "đâu", "sao", "bao_nhiêu",
    "mấy", "ai", "thế_nào", "như_thế_nào", "tại_sao", "vì_sao", "khi_nào",
    "bao_giờ", "liệu", "có_phải", "phải", "cần", "nên", "có_thể", "hãy",
    "xin", "vui_lòng", "dưới_đây", "sau_đây", "ở", "bên", "ngoài", "chính",
    "từng", "cả", "chưa", "rồi", "xong", "vừa", "mới", "ngay", "luôn",
    "thường", "thêm", "nữa", "thôi", "đây", "kia", "ấy", "họ", "chúng_ta",
    "chúng_tôi", "bạn", "tôi", "anh", "chị", "ông", "bà", "cô", "chú",
    "mình", "người_ta", "nó", "cô_ấy", "anh_ấy", "họ_đã", "bất_kỳ", "bất_cứ",
    "số_lượng_của", "dựa_trên", "dựa_vào", "liệt_kê", "được_liệt_kê",
    "cụ_thể", "những_gì", "cái", "chiếc", "con", "quyển", "cuốn", "việc",
    "sự", "tính", "cách", "lần", "điều", "chỗ", "nơi", "phần", "bộ",
    "mục", "loại", "dạng", "kiểu", "bài", "câu", "chữ", "tờ", "trang",
}


# ---------------------------------------------------------------------------
# Equivalence Classes (Lớp tương đương — CS419 Slide 11)
# Maps abbreviations, variants, and table shorthand to canonical forms.
# ---------------------------------------------------------------------------
EQUIVALENCE_CLASSES: Dict[str, str] = {
    # Locations / Organizations
    "tphcm": "hồ_chí_minh",
    "tp.hcm": "hồ_chí_minh",
    "tp_hcm": "hồ_chí_minh",
    "hcm": "hồ_chí_minh",
    "sài_gòn": "hồ_chí_minh",
    "hn": "hà_nội",
    "đn": "đà_nẵng",
    "vn": "việt_nam",
    "việt_nam": "việt_nam",
    "usa": "mỹ",
    "hoa_kỳ": "mỹ",
    "uk": "anh",
    "nhật": "nhật_bản",
    "hàn": "hàn_quốc",
    "tq": "trung_quốc",
    # Education / Tech / Admin abbreviations
    "đh": "đại_học",
    "đhqg": "đại_học_quốc_gia",
    "cntt": "công_nghệ_thông_tin",
    "khmt": "khoa_học_máy_tính",
    "ktpm": "kỹ_thuật_phần_mềm",
    "ttnt": "trí_tuệ_nhân_tạo",
    "httt": "hệ_thống_thông_tin",
    "đgnl": "đánh_giá_năng_lực",
    "thpt": "trung_học_phổ_thông",
    "sv": "sinh_viên",
    "gv": "giảng_viên",
    "cbnv": "cán_bộ_nhân_viên",
    "nv": "nhân_viên",
    "kh": "khách_hàng",
    "ncc": "nhà_cung_cấp",
    "sp": "sản_phẩm",
    "dv": "dịch_vụ",
    "cty": "công_ty",
    "tnhh": "trách_nhiệm_hữu_hạn",
    "cp": "cổ_phần",
    "dn": "doanh_nghiệp",
    # Finance / Accounting / Table Headers
    "bctc": "báo_cáo_tài_chính",
    "dt": "doanh_thu",
    "ln": "lợi_nhuận",
    "lnst": "lợi_nhuận_sau_thuế",
    "lntt": "lợi_nhuận_trước_thuế",
    "tscđ": "tài_sản_cố_định",
    "tsnh": "tài_sản_ngắn_hạn",
    "sl": "số_lượng",
    "đvt": "đơn_vị_tính",
    "sđt": "số_điện_thoại",
    "đt": "điện_thoại",
    "đc": "địa_chỉ",
    "ns": "ngày_sinh",
    "gt": "giới_tính",
    "tb": "trung_bình",
    "tổng_cộng": "tổng",
    "vnd": "đồng",
    "vnđ": "đồng",
    # Time quarters / months shorthand
    "q1": "quý_1",
    "q2": "quý_2",
    "q3": "quý_3",
    "q4": "quý_4",
    "t1": "tháng_1",
    "t2": "tháng_2",
    "t3": "tháng_3",
    "t4": "tháng_4",
    "t5": "tháng_5",
    "t6": "tháng_6",
    "t7": "tháng_7",
    "t8": "tháng_8",
    "t9": "tháng_9",
    "t10": "tháng_10",
    "t11": "tháng_11",
    "t12": "tháng_12",
    # Measurement unit equivalence words
    "phần_trăm": "pct",
    "tỉ": "tỷ",
    "ngàn": "nghìn",
    "kilogam": "kg",
    "kilogram": "kg",
    "kilômét": "km",
    "kilomet": "km",
    "mét": "m",
    "xentimét": "cm",
    "milimét": "mm",
    "miligam": "mg",
    "gam": "g",
    "gram": "g",
    "lít": "l",
    "giờ": "h",
    "hertz": "hz",
    "vôn": "v",
    "volt": "v",
    "ampe": "a",
    "ampere": "a",
    "oát": "w",
    "watt": "w",
}


# ---------------------------------------------------------------------------
# Curated Multi-Domain Vietnamese Compound Word Lexicon (2–4 syllables)
# Covers core vocabulary across GN-TRVN domains (business, tech, finance,
# healthcare, education, HR, logistics, retail, agriculture, media, admin).
# ---------------------------------------------------------------------------
VN_COMPOUND_LEXICON: Set[str] = {
    # Fixed multi-word domain idioms/terms ONLY (3–4 syllables).
    # Avoids syntactic NP prefix-stealers (e.g. 'tên khách hàng', 'mã sản phẩm',
    # 'tổng lợi nhuận', 'thời gian thực hiện') that break header-query matching.
    "công nghệ thông tin", "khoa học máy tính", "kỹ thuật phần mềm",
    "trí tuệ nhân tạo", "hệ thống thông tin", "đánh giá năng lực",
    "báo cáo tài chính", "lợi nhuận sau thuế", "lợi nhuận trước thuế",
    "tài sản cố định", "tài sản ngắn hạn", "trách nhiệm hữu hạn",
    "đại học quốc gia", "trung học phổ thông", "cơ sở hạ tầng",
    "vốn chủ sở hữu", "nợ phải trả", "doanh thu thuần",
    "lưu trữ đám mây", "an ninh mạng", "cơ sở dữ liệu",
    "hồ chí minh", "nhà cung cấp", "số điện thoại",
    "phim cách nhiệt", "rượu nấm linh chi", "không lãi suất",
    "tối ưu hóa", "hạn sử dụng",
    # True atomic 2-syllable Vietnamese compounds
    "tất cả", "toàn bộ", "bao nhiêu", "thế nào", "tại sao", "vì sao",
    "khi nào", "bao giờ", "có phải", "có thể", "vui lòng", "dưới đây",
    "sau đây", "chúng ta", "chúng tôi", "người ta", "cô ấy", "anh ấy",
    "bất kỳ", "bất cứ", "dựa trên", "dựa vào", "liệt kê", "cụ thể",
    "việt nam", "hà nội", "đà nẵng", "cần thơ", "hải phòng", "nhật bản",
    "hàn quốc", "trung quốc", "hoa kỳ", "thái lan", "singapore", "châu âu",
    "châu á", "đông nam", "miền bắc", "miền trung", "miền nam",
    "sài gòn", "đại học", "sinh viên", "giảng viên", "học viên", "học sinh",
    "nhân viên", "khách hàng", "đối tác", "doanh nghiệp", "công ty", "tập đoàn",
    "cửa hàng", "nhà hàng", "khách sạn", "bệnh viện", "trường học", "ngân hàng",
    "nhà thờ", "chính phủ", "quốc gia", "thành phố", "địa phương", "khu vực",
    "vùng miền", "lĩnh vực", "chuyên ngành", "ngành học", "môn học", "khóa học",
    "học phí", "điểm chuẩn", "tín chỉ", "học kỳ", "tuyển sinh", "đào tạo",
    "nghiên cứu", "thí nghiệm", "thử nghiệm", "khảo sát", "thống kê", "báo cáo",
    "tài liệu", "dữ liệu", "thông tin", "nội dung", "mô tả", "ghi chú",
    "ví dụ", "nhận xét", "đánh giá", "xếp hạng", "phân loại", "phân tích",
    "so sánh", "tổng hợp", "tổng cộng", "trung bình", "tỷ lệ", "phần trăm",
    "số lượng", "khối lượng", "trọng lượng", "kích thước", "chiều dài",
    "chiều rộng", "chiều cao", "diện tích", "thể tích", "dung lượng",
    "dung tích", "thời lượng", "thời gian", "thời điểm", "thời hạn",
    "tốc độ", "tần số", "tần suất", "liều lượng", "nồng độ", "nhiệt độ",
    "độ ẩm", "áp suất", "điện áp", "dòng điện", "dòng vào", "dòng ra",
    "công suất", "hiệu suất", "năng suất", "chất lượng", "tiêu chuẩn",
    "thông số", "kỹ thuật", "nguyên lý", "cấu tạo", "chức năng", "tính năng",
    "ưu điểm", "nhược điểm", "hạn chế", "lợi ích", "tác dụng", "tác hại",
    "sức khỏe", "y tế", "bệnh nhân", "bác sĩ", "điều trị", "triệu chứng",
    "chẩn đoán", "xét nghiệm", "dùng thuốc", "phòng ngừa", "dịch bệnh",
    "sản phẩm", "dịch vụ", "hàng hóa", "vật tư", "thiết bị", "máy móc",
    "phần mềm", "phần cứng", "ứng dụng", "hệ thống", "mạng lưới", "giải pháp",
    "máy chủ", "máy tính", "điện thoại", "màn hình", "bàn phím", "biến dòng",
    "thời trang", "thực phẩm", "đồ uống", "mỹ phẩm", "nội thất", "xây dựng",
    "giao thông", "vận tải", "vận chuyển", "giao hàng", "đặt hàng",
    "đơn hàng", "hóa đơn", "hợp đồng", "giao dịch", "thanh toán", "trả góp",
    "lãi suất", "tín dụng", "bảo hiểm", "thuế suất", "ngân sách", "kinh phí",
    "doanh thu", "lợi nhuận", "chi phí", "chi tiêu", "thu nhập", "tiết kiệm",
    "đầu tư", "tài chính", "kế toán", "kiểm toán", "chứng khoán", "cổ phiếu",
    "trái phiếu", "tài sản", "nguồn vốn", "dòng tiền", "tồn kho", "kho hàng",
    "đơn giá", "giá bán", "giá mua", "giá gốc", "giá trị", "thành tiền",
    "giảm giá", "chiết khấu", "ưu đãi", "khuyến mãi", "miễn phí", "bảo hành",
    "địa chỉ", "liên hệ", "liên lạc", "hỗ trợ", "tư vấn", "yêu cầu",
    "nhu cầu", "mục tiêu", "kế hoạch", "dự kiến", "dự án", "hoạt động",
    "nhiệm vụ", "công việc", "quy trình", "tiến độ", "trạng thái", "tình trạng",
    "kết quả", "thành tích", "chỉ tiêu", "mức độ", "hài lòng", "quan tâm",
    "quan hệ", "trách nhiệm", "phụ trách", "quản lý", "giám đốc",
    "trưởng phòng", "nhân sự", "tuyển dụng", "tiền lương", "phụ cấp",
    "thưởng tết", "ngày công", "nghỉ phép", "chức vụ", "phòng ban", "bộ phận",
    "chi nhánh", "trụ sở", "văn phòng", "nhà máy", "phân xưởng", "kho bãi",
    "tăng cường", "mở rộng", "nâng cấp", "cải thiện", "phát triển", "triển khai",
    "thực hiện", "hoàn thành", "cập nhật", "kiểm tra", "theo dõi", "giám sát",
    "duy trì", "bảo trì", "sửa chữa", "thay thế", "lắp đặt", "vận hành",
    "sử dụng", "tiêu thụ", "tiêu tốn", "sản xuất", "chế biến", "xuất khẩu",
    "nhập khẩu", "kinh doanh", "tiếp thị", "quảng cáo", "truyền thông",
    "hợp tác", "đàm phán", "ký kết", "tham gia", "tổ chức", "sự kiện",
    "chương trình", "chiến dịch", "khai trương", "ra mắt", "phát hành",
    "công bố", "ban hành", "quy định", "chính sách", "điều khoản", "luật pháp",
    "hiện tại", "gần nhất", "tiếp theo", "ban đầu", "cuối cùng", "trung gian",
    "hàng ngày", "hàng tuần", "hàng tháng", "hàng quý", "hàng năm", "định kỳ",
    "ngắn hạn", "trung hạn", "dài hạn", "tối đa", "tối thiểu", "bình quân",
    "lớn nhất", "nhỏ nhất", "cao nhất", "thấp nhất", "nhiều nhất", "ít nhất",
    "dài nhất", "ngắn nhất", "nhanh nhất", "chậm nhất", "tốt nhất", "rẻ nhất",
    "đắt nhất", "mới nhất", "cũ nhất", "sớm nhất", "muộn nhất", "vượt quá",
    "rất tốt", "tạm ổn", "trung bình", "hết hàng", "còn hàng", "sắp hết",
    "thành viên", "ngôn ngữ", "danh sách", "mã hóa", "kích cỡ", "màu sắc",
    "chất liệu", "thương hiệu", "nhãn hiệu", "mẫu mã", "phiên bản", "thế hệ",
    "tài khoản", "mật khẩu", "bảo mật", "quyền hạn", "nhật ký", "lịch trình",
    "lịch học", "lịch thi", "lịch làm", "ca làm", "học bổng", "khen thưởng",
    "kỷ luật", "điểm số", "điểm thi", "học lực", "hạnh kiểm", "tốt nghiệp",
    "đăng ký", "xác nhận", "phê duyệt", "từ chối", "hủy bỏ", "tạm dừng",
    "hoàn trả", "khiếu nại", "phản hồi", "đóng góp", "tài trợ", "học thuật",
    "thiết kế", "đồ họa", "lập trình", "phân bổ", "dự toán", "quyết toán",
    "hiệu quả", "rủi ro", "an toàn", "bền vững", "hữu cơ", "sinh học",
    "hóa học", "vật lý", "toán học", "văn học", "lịch sử", "địa lý",
    "nông nghiệp", "công nghiệp", "thương mại", "du lịch", "giáo dục",
    "môi trường", "năng lượng", "tài nguyên", "khí hậu", "thời tiết",
    "dân số", "lao động", "việc làm", "an sinh", "xã hội", "văn hóa",
    "thể thao", "giải trí", "âm nhạc", "điện ảnh", "trò chơi", "ẩm thực",
    "thực đơn", "món ăn", "nguyên liệu", "gia vị", "dinh dưỡng", "năng suất",
    "cây trồng", "vật nuôi", "thủy sản", "lâm nghiệp", "phân bón",
    "đăng nhập", "truy cập", "tìm kiếm", "lưu trữ", "sao lưu", "khôi phục",
    "kết nối", "băng thông", "độ trễ", "máy ảnh", "âm thanh", "hình ảnh",
    "tiền mặt", "chuyển khoản", "hóa chất", "kháng sinh",
    "tiêm chủng", "vắc xin", "phẫu thuật", "cấp cứu", "nội trú", "ngoại trú",
    "bảo quản", "đóng gói", "nhãn mác", "kiểm định", "chứng nhận", "giấy phép",
    "răng miệng", "phòng the", "kiểm soát", "dịch bệnh", "trung tâm",
    "báo chí", "tạp chí", "xuất bản", "tác phẩm", "đạo diễn",
    "diễn viên", "doanh số", "thị phần", "tăng trưởng", "suy giảm", "biến động",
    "ổn định", "khả năng", "tiềm năng", "xu hướng", "chiến lược", "chính xác",
}

# Build fast trie/prefix lookup for Longest-Match segmentation
_MAX_COMPOUND_LEN = 4
_COMPOUND_TUPLES: Set[Tuple[str, ...]] = {
    tuple(w.split()) for w in VN_COMPOUND_LEXICON
}

# Token regex:
# - Matches alphanumeric codes with hyphens/dots/slashes inside (e.g., WP-660, E5, M1, 500mg, 2024-06-15, tp.hcm)
# - Matches decimals/numbers with units or % (e.g., 10.5%, 1,500,000, 30-50)
# - Matches Vietnamese alphabetic words (Unicode letters)
_RAW_TOKEN_RE = re.compile(
    r"""
    \b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b             | # ISO date YYYY-MM-DD
    \b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b           | # VN date DD/MM/YYYY
    \b[a-zA-Z]{1,5}[-_]?\d+[a-zA-Z0-9\-]*\b     | # Codes: M1, WP-660, CS419, Q1, E5
    \b\d+(?:[.,]\d+)*%?(?:[a-zA-ZÀ-ỹµ²³]+)?\b   | # Numbers or attached units: 500mg, 30%, 1.500
    \b(?:tp\.hcm|t\.p\.hcm)\b                   | # Special dotted VN abbreviations
    [a-zA-ZÀ-ỹ_]+                                 # Vietnamese/Latin words
    """,
    re.VERBOSE | re.UNICODE | re.IGNORECASE,
)

# Markdown decorative markup to strip before tokenization
_MD_STRIP_RE = re.compile(r"[*_`~#>]+")

_NUM_UNIT_ATTACHED_RE = re.compile(
    r"(\d+(?:[.,]\d+)*)(%|kg|g|mg|km|cm|mm|m|l|ml|hz|khz|mhz|kw|mw|w|v|kv|a|ma|vnd|vnđ|usd|đ|h|s|gb|mb|tb|ghz)"
)


def normalize_unicode(text: str) -> str:
    """Normalize text to NFC and clean Markdown inline formatting."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _MD_STRIP_RE.sub(" ", text)
    return text.lower()


def is_code_or_number_token(tok: str) -> bool:
    """Return True if token is a numeric literal, date, or alphanumeric identifier."""
    if not tok:
        return False
    if tok.startswith(("date:", "year:", "ym:", "val:", "unit:")):
        return True
    has_digit = any(ch.isdigit() for ch in tok)
    return has_digit


class VietnameseTokenizer:
    """Fast, deterministic Vietnamese tokenizer with configurable word segmentation
    and Equivalence Classes mapping.

    Modes:
      - use_compound_segmentation=True: Longest-Match Vietnamese compound words
        (e.g., 'doanh thu' -> 'doanh_thu', 'lợi nhuận sau thuế' -> 'lợi_nhuận_sau_thuế').
      - use_compound_segmentation=False: Syllable-level baseline (for Chapter 2 comparison!).
      - use_equivalence_classes=True: Maps abbreviations & unit synonyms to canonical terms.
      - remove_stopwords=True: Filters Vietnamese stopwords.
    """

    def __init__(
        self,
        use_compound_segmentation: bool = True,
        use_equivalence_classes: bool = True,
        remove_stopwords: bool = True,
        extra_stopwords: Optional[Iterable[str]] = None,
        extra_equivalences: Optional[Dict[str, str]] = None,
    ) -> None:
        self.use_compound_segmentation = use_compound_segmentation
        self.use_equivalence_classes = use_equivalence_classes
        self.remove_stopwords = remove_stopwords
        self.stopwords: Set[str] = set(VIETNAMESE_STOPWORDS)
        if extra_stopwords:
            self.stopwords.update(extra_stopwords)
        self.equiv: Dict[str, str] = dict(EQUIVALENCE_CLASSES)
        if extra_equivalences:
            self.equiv.update(extra_equivalences)

    def raw_syllables(self, text: str) -> List[str]:
        """Extract normalized raw tokens/syllables before compound merging or stopword removal."""
        norm = normalize_unicode(text)
        tokens: List[str] = []
        for match in _RAW_TOKEN_RE.finditer(norm):
            tok = match.group(0).strip("_-.")
            if not tok:
                continue
            # Split attached number+unit like '500mg' -> ['500', 'mg'] while preserving codes like 'wp-660' or 'm1'
            if tok[0].isdigit() and not tok[-1].isdigit():
                m_num_unit = _NUM_UNIT_ATTACHED_RE.fullmatch(tok)
                if m_num_unit:
                    tokens.append(m_num_unit.group(1))
                    unit_part = m_num_unit.group(2)
                    tokens.append("pct" if unit_part == "%" else unit_part)
                    continue
            tokens.append(tok)
        return tokens

    def segment_compounds(self, syllables: List[str]) -> List[str]:
        """Greedy Longest-Match Vietnamese compound word segmentation (window 2..4)."""
        if not self.use_compound_segmentation or len(syllables) < 2:
            return syllables
        out: List[str] = []
        i = 0
        n = len(syllables)
        while i < n:
            matched = False
            max_len = min(_MAX_COMPOUND_LEN, n - i)
            for length in range(max_len, 1, -1):
                tup = tuple(syllables[i : i + length])
                if tup in _COMPOUND_TUPLES:
                    out.append("_".join(tup))
                    i += length
                    matched = True
                    break
            if not matched:
                out.append(syllables[i])
                i += 1
        return out

    def apply_equivalence(self, tokens: List[str]) -> List[str]:
        """Map abbreviations/synonyms to canonical equivalence class representatives."""
        if not self.use_equivalence_classes:
            return tokens
        equiv = self.equiv
        return [equiv.get(t, t) for t in tokens]

    def tokenize(
        self,
        text: str,
        remove_stopwords: Optional[bool] = None,
    ) -> List[str]:
        """Full tokenization pipeline returning canonical terms."""
        syls = self.raw_syllables(text)
        toks = self.segment_compounds(syls)
        toks = self.apply_equivalence(toks)
        do_rm = self.remove_stopwords if remove_stopwords is None else remove_stopwords
        if do_rm:
            sw = self.stopwords
            toks = [t for t in toks if t not in sw and len(t) > 0]
        return toks
