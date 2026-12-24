"""Vietnamese Numeric, Unit, Date, Code & Comparison Value Extractor/Normalizer (Quân — Chapter 2).

Solves three major failure modes of flat bag-of-words retrieval on Markdown tables:
  1. Unit & scale mismatches: '1.5 tỷ đồng' <-> '1,500 triệu VNĐ' <-> '1500000000',
     '500mg' <-> '0.5 g', '2 tấn' <-> '2000 kg', '1.2 kW' <-> '1200 W'.
  2. Date format mismatches: 'ngày 10 tháng 6 năm 2024' <-> '10/06/2024' <-> '2024-06-10'.
  3. Header-to-cell unit inheritance: Column header 'Công suất (W)' propagates
     canonical dimension POWER_W to bare numeric cell '1100'.
  4. Query inequality/range extraction: 'trên 27 điểm', 'dưới 50 triệu',
     'từ 30 đến 50 món', 'khoảng 100 kg', '> 1000 W'.
"""

from __future__ import annotations

import datetime
import re
from typing import Dict, List, Optional, Tuple

from vn_table_ir.schemas import Comparator, NormalizedValue, Zone


# ---------------------------------------------------------------------------
# Canonical Unit Conversion Table -> (canonical_dimension, multiplier_to_base)
# ---------------------------------------------------------------------------
UNIT_SPECS: Dict[str, Tuple[str, float]] = {
    # Vietnamese Currency (base = VND)
    "tỷ đồng": ("CURRENCY_VND", 1e9),
    "tỉ đồng": ("CURRENCY_VND", 1e9),
    "tỷ vnđ": ("CURRENCY_VND", 1e9),
    "tỷ vnd": ("CURRENCY_VND", 1e9),
    "tỷ đ": ("CURRENCY_VND", 1e9),
    "tỷ": ("CURRENCY_VND", 1e9),
    "tỉ": ("CURRENCY_VND", 1e9),
    "triệu đồng": ("CURRENCY_VND", 1e6),
    "triệu vnđ": ("CURRENCY_VND", 1e6),
    "triệu vnd": ("CURRENCY_VND", 1e6),
    "triệu đ": ("CURRENCY_VND", 1e6),
    "tr.đ": ("CURRENCY_VND", 1e6),
    "tr": ("CURRENCY_VND", 1e6),
    "triệu": ("CURRENCY_VND", 1e6),
    "nghìn đồng": ("CURRENCY_VND", 1e3),
    "ngàn đồng": ("CURRENCY_VND", 1e3),
    "nghìn vnđ": ("CURRENCY_VND", 1e3),
    "nghìn": ("CURRENCY_VND", 1e3),
    "ngàn": ("CURRENCY_VND", 1e3),
    "vnđ": ("CURRENCY_VND", 1.0),
    "vnd": ("CURRENCY_VND", 1.0),
    "đồng": ("CURRENCY_VND", 1.0),
    "đ": ("CURRENCY_VND", 1.0),
    # Foreign Currency
    "triệu usd": ("CURRENCY_USD", 1e6),
    "nghìn usd": ("CURRENCY_USD", 1e3),
    "usd": ("CURRENCY_USD", 1.0),
    "đô la": ("CURRENCY_USD", 1.0),
    "$": ("CURRENCY_USD", 1.0),
    "eur": ("CURRENCY_EUR", 1.0),
    # Percentage
    "%": ("PCT", 1.0),
    "phần trăm": ("PCT", 1.0),
    "pct": ("PCT", 1.0),
    # Mass (base = kg)
    "tấn": ("MASS_KG", 1e3),
    "tạ": ("MASS_KG", 1e2),
    "yến": ("MASS_KG", 10.0),
    "kg": ("MASS_KG", 1.0),
    "kilogam": ("MASS_KG", 1.0),
    "g": ("MASS_KG", 1e-3),
    "gam": ("MASS_KG", 1e-3),
    "gram": ("MASS_KG", 1e-3),
    "mg": ("MASS_KG", 1e-6),
    "miligam": ("MASS_KG", 1e-6),
    # Length (base = m)
    "km": ("LENGTH_M", 1e3),
    "m": ("LENGTH_M", 1.0),
    "mét": ("LENGTH_M", 1.0),
    "cm": ("LENGTH_M", 1e-2),
    "mm": ("LENGTH_M", 1e-3),
    # Area (base = m2)
    "km2": ("AREA_M2", 1e6),
    "km²": ("AREA_M2", 1e6),
    "ha": ("AREA_M2", 1e4),
    "hecta": ("AREA_M2", 1e4),
    "m2": ("AREA_M2", 1.0),
    "m²": ("AREA_M2", 1.0),
    # Volume (base = l)
    "m3": ("VOL_L", 1e3),
    "m³": ("VOL_L", 1e3),
    "lít": ("VOL_L", 1.0),
    "l": ("VOL_L", 1.0),
    "ml": ("VOL_L", 1e-3),
    # Electrical / Physics (super common in GN-TRVN technical tables!)
    "mhz": ("FREQ_HZ", 1e6),
    "khz": ("FREQ_HZ", 1e3),
    "hz": ("FREQ_HZ", 1.0),
    "mw": ("POWER_W", 1e6),
    "kw": ("POWER_W", 1e3),
    "w": ("POWER_W", 1.0),
    "kv": ("VOLT_V", 1e3),
    "v": ("VOLT_V", 1.0),
    "vôn": ("VOLT_V", 1.0),
    "a": ("AMP_A", 1.0),
    "ma": ("AMP_A", 1e-3),
    # Data storage (base = MB)
    "tb": ("DATA_MB", 1e6),
    "gb": ("DATA_MB", 1e3),
    "mb": ("DATA_MB", 1.0),
    "kb": ("DATA_MB", 1e-3),
    # Duration (base = minute)
    "giờ": ("DUR_MIN", 60.0),
    "tiếng": ("DUR_MIN", 60.0),
    "phút": ("DUR_MIN", 1.0),
    "giây": ("DUR_MIN", 1.0 / 60.0),
    "ngày": ("DUR_DAY", 1.0),
    "tháng": ("DUR_DAY", 30.0),
    "năm": ("DUR_DAY", 365.0),
    # Score / Education
    "điểm": ("SCORE", 1.0),
    "tín chỉ": ("CREDIT", 1.0),
    # Temperature
    "°c": ("TEMP_C", 1.0),
    "độ c": ("TEMP_C", 1.0),
}

# Sort unit keys longest-first for regex alternation
_SORTED_UNIT_KEYS = sorted(UNIT_SPECS.keys(), key=len, reverse=True)
_UNIT_ALT = "|".join(re.escape(k) for k in _SORTED_UNIT_KEYS)

# Regex for inferring a column unit from a header like "Công suất (W)", "Doanh thu (tỷ đồng)", "Tỷ lệ (%)"
_HEADER_UNIT_PAREN_RE = re.compile(r"\(([^()]{1,25})\)")

# Multi-granularity Date / Temporal patterns
_DATE_ISO_RE = re.compile(r"\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_DATE_VN_SLASH_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/]((?:19|20)\d{2})\b")
_DATE_VN_TEXT_RE = re.compile(
    r"\bngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+((?:19|20)\d{2}))?\b",
    re.IGNORECASE,
)
_DATE_SHORT_SLASH_RE = re.compile(
    r"(?:ngày|từ|đến|tới|vào)\s+(\d{1,2})/(\d{1,2})\b(?!/\d)",
    re.IGNORECASE,
)
_MONTH_YEAR_VN_RE = re.compile(
    r"\btháng\s+(\d{1,2})\s+năm\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_MONTH_YEAR_SLASH_RE = re.compile(r"\b(\d{1,2})/((?:19|20)\d{2})\b")
_QUARTER_YEAR_RE = re.compile(
    r"\b(?:quý|q)\s*([1-4])\s*(?:năm\s+|/)((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:năm\s+)?((?:19|20)\d{2})\b", re.IGNORECASE)

# Alphanumeric identifier codes (e.g. M1, WP-660, CS419, RON-95, QĐ-123, B2B)
_CODE_RE = re.compile(r"\b([a-zA-Z]{1,6}[-_]?\d+[a-zA-Z0-9\-]*)\b")

# Range pattern: "từ 30 đến 50 món", "30 - 50 triệu", "trong khoảng 20 đến 30%"
_NUM_STR = r"\d+(?:[.,]\d+)*"
_RANGE_RE = re.compile(
    rf"(?:(?:từ|trong\s+khoảng|khoảng)\s+)?({_NUM_STR})\s*(?:đến|tới|-|–|~)\s*({_NUM_STR})\s*({_UNIT_ALT})?(?=\s|$|[,.;:?!)\]|])",
    re.IGNORECASE,
)

# Inequality / approx number pattern (for queries) vs lightweight doc number pattern (5x faster for indexing)
_CMP_NUM_RE = re.compile(
    rf"(?:(>=|<=|>|<|≥|≤|~|không\s+quá|không\s+vượt\s+quá|tối\s+đa|ít\s+nhất|tối\s+thiểu|trên|vượt\s+quá|vượt|lớn\s+hơn|cao\s+hơn|nhiều\s+hơn|hơn|dưới|nhỏ\s+hơn|thấp\s+hơn|ít\s+hơn|khoảng|xấp\s+xỉ|tầm|gần)\s*)?"
    rf"({_NUM_STR})\s*({_UNIT_ALT})?(?=\s|$|[,.;:?!)\]|])",
    re.IGNORECASE,
)
_DOC_NUM_RE = re.compile(
    rf"()({_NUM_STR})\s*({_UNIT_ALT})?(?=\s|$|[,.;:?!)\]|])",
    re.IGNORECASE,
)

# Superlative / aggregation / comparison intent cues in Vietnamese queries
_AGG_INTENT_RE = re.compile(
    r"\b(lớn\s+nhất|nhỏ\s+nhất|cao\s+nhất|thấp\s+nhất|nhiều\s+nhất|ít\s+nhất|"
    r"dài\s+nhất|ngắn\s+nhất|nhanh\s+nhất|rẻ\s+nhất|đắt\s+nhất|sớm\s+nhất|"
    r"muộn\s+nhất|gần\s+nhất|tổng\s+cộng|tổng\s+số|tổng\s+tiền|tổng\s+doanh|"
    r"trung\s+bình|bình\s+quân|vượt\s+quá|cao\s+hơn|thấp\s+hơn|so\s+sánh|"
    r"chênh\s+lệch|tăng\s+trưởng|bao\s+nhiêu)\b",
    re.IGNORECASE,
)


def has_numeric_aggregation_intent(query_text: str) -> bool:
    """Detect whether a Vietnamese query asks for superlative, aggregation, or comparison."""
    return bool(_AGG_INTENT_RE.search(query_text or ""))


def parse_vn_number(raw: str) -> Optional[float]:
    """Parse Vietnamese and international formatted numbers robustly.

    Examples:
      - '1.500.000' -> 1500000.0 (VN thousands separator)
      - '1,500,000' -> 1500000.0 (EN thousands separator)
      - '1.500,25'  -> 1500.25   (VN decimal comma)
      - '1,500.25'  -> 1500.25   (EN decimal dot)
      - '7.5'       -> 7.5
      - '7,5'       -> 7.5
      - '1.500'     -> 1500.0    (3 digits after single dot with >=1 leading digit, heuristic)
    """
    s = raw.strip()
    if not s:
        return None
    try:
        if "." in s and "," in s:
            if s.rfind(",") > s.rfind("."):
                # VN format: 1.500.000,50
                s = s.replace(".", "").replace(",", ".")
            else:
                # EN format: 1,500,000.50
                s = s.replace(",", "")
            return float(s)
        if s.count(".") > 1:
            return float(s.replace(".", ""))
        if s.count(",") > 1:
            return float(s.replace(",", ""))
        if "," in s:
            parts = s.split(",")
            if len(parts[1]) == 3 and len(parts[0]) <= 3 and int(parts[0]) > 0:
                return float(parts[0] + parts[1])
            return float(s.replace(",", "."))
        if "." in s:
            parts = s.split(".")
            if len(parts[1]) == 3 and len(parts[0]) <= 3 and int(parts[0]) > 0:
                # Ambiguous e.g. '1.500' -> in VN tables usually 1500
                return float(parts[0] + parts[1])
            return float(s)
        return float(s)
    except ValueError:
        return None


def _map_comparator(cue: Optional[str]) -> Comparator:
    if not cue:
        return Comparator.EQ
    c = " ".join(cue.lower().split())
    if c in (">=", "≥", "ít nhất", "tối thiểu"):
        return Comparator.GTE
    if c in (">", "trên", "vượt quá", "vượt", "lớn hơn", "cao hơn", "nhiều hơn", "hơn"):
        return Comparator.GT
    if c in ("<=", "≤", "không quá", "không vượt quá", "tối đa"):
        return Comparator.LTE
    if c in ("<", "dưới", "nhỏ hơn", "thấp hơn", "ít hơn"):
        return Comparator.LT
    if c in ("~", "khoảng", "xấp xỉ", "tầm", "gần"):
        return Comparator.APPROX
    return Comparator.EQ


def infer_header_unit(header_text: str) -> Optional[Tuple[str, float, str]]:
    """Infer (dimension, multiplier, unit_raw) from a column header like 'Công suất (W)'."""
    low = (header_text or "").lower().strip()
    # 1. Explicit parentheses e.g., "(tỷ đồng)", "(Hz)", "(%)"
    for m in _HEADER_UNIT_PAREN_RE.finditer(low):
        inside = m.group(1).strip()
        if inside in UNIT_SPECS:
            dim, mult = UNIT_SPECS[inside]
            return dim, mult, inside
        # Check prefix/submatch inside parentheses e.g. "đơn vị: tỷ đồng"
        for uk in _SORTED_UNIT_KEYS:
            if len(uk) >= 2 and re.search(rf"(?:^|[\s:/]){re.escape(uk)}(?:$|[\s:/])", inside):
                dim, mult = UNIT_SPECS[uk]
                return dim, mult, uk
    # 2. Implicit domain keywords in Vietnamese headers
    if any(k in low for k in ("tỷ lệ", "phần trăm", "%")):
        return "PCT", 1.0, "%"
    if any(k in low for k in ("chi phí", "kinh phí", "doanh thu", "lợi nhuận", "thu nhập", "chi tiêu", "giá bán", "đơn giá", "học phí", "số tiền", "tiền lương")):
        if "tỷ" in low or "tỉ" in low:
            return "CURRENCY_VND", 1e9, "tỷ đồng"
        if "triệu" in low:
            return "CURRENCY_VND", 1e6, "triệu đồng"
        if "usd" in low or "$" in low:
            return "CURRENCY_USD", 1.0, "usd"
        return "CURRENCY_VND", 1.0, "vnđ"
    if any(k in low for k in ("điểm chuẩn", "điểm thi", "điểm trung bình")):
        return "SCORE", 1.0, "điểm"
    if "năm" in low and ("ngày" not in low):
        return "TIME_YEAR", 1.0, "năm"
    return None


def _safe_date_ordinal(y: int, m: int, d: int) -> Optional[Tuple[int, str]]:
    try:
        dt = datetime.date(y, m, d)
        return dt.toordinal(), f"{y:04d}-{m:02d}-{d:02d}"
    except ValueError:
        return None


# Vietnamese ordinal/label prefixes whose immediately following bare number is a label, NOT a quantitative value
_ORDINAL_PREFIX_RE = re.compile(
    r"(?:tháng|quý|tuần|ngày|thứ|bài\s+thứ|bài|mục|phần|chương|lần|câu|tầng|quận|phường|"
    r"hạng|loại|nhóm|giai\s+đoạn|bước|đợt|học\s+kỳ|kỳ|khóa|lớp|mã|stt|id|số\s+thứ\s+tự)\s+$",
    re.IGNORECASE,
)

_HAS_DIGIT_RE = re.compile(r"\d")


def extract_values_and_canonical_tokens(
    text: str,
    zone: Zone = Zone.OUTSIDE,
    table_id: int = -1,
    row: int = -1,
    col: int = -1,
    inherited_unit: Optional[Tuple[str, float, str]] = None,
    parse_comparators: bool = False,
) -> Tuple[List[NormalizedValue], List[str]]:
    """Extract canonical NormalizedValue objects AND extra canonical index tokens
    (e.g. 'date:2024-06-10', 'year:2024', 'ym:2024-06') from text.

    Args:
        text: Input string (cell, header, outside prose, or query).
        zone, table_id, row, col: Coordinate metadata attached to each NormalizedValue.
        inherited_unit: Optional (dimension, multiplier, unit_raw) inherited from column header.
        parse_comparators: True when analyzing queries (captures >, <, range, approx).
    """
    if not text or not _HAS_DIGIT_RE.search(text):
        return [], []

    values: List[NormalizedValue] = []
    extra_tokens: List[str] = []
    consumed_spans: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= cs or s >= ce) for cs, ce in consumed_spans)

    def _add_full_date(y: int, mo: int, d: int, raw: str, s: int, e: int) -> None:
        res = _safe_date_ordinal(y, mo, d)
        if not res:
            return
        ordinal, iso = res
        consumed_spans.append((s, e))
        values.append(
            NormalizedValue(
                raw_text=raw,
                value=float(ordinal),
                value_high=None,
                dimension="DATE_ORD",
                unit_raw="date",
                comparator=Comparator.EQ,
                code_str=iso,
                zone=zone,
                table_id=table_id,
                row=row,
                col=col,
            )
        )
        # On document indexing, also project full dates into YM_ORD and MD_ORD so partial
        # temporal queries ("tháng 6 năm 2024", "ngày 20/6") match ISO dates in tables cleanly.
        if not parse_comparators:
            values.append(
                NormalizedValue(
                    raw_text=raw,
                    value=float(y * 12 + mo),
                    value_high=None,
                    dimension="YM_ORD",
                    unit_raw="ym",
                    comparator=Comparator.EQ,
                    code_str=f"{y:04d}-{mo:02d}",
                    zone=zone,
                    table_id=table_id,
                    row=row,
                    col=col,
                )
            )
            values.append(
                NormalizedValue(
                    raw_text=raw,
                    value=float(mo * 32 + d),
                    value_high=None,
                    dimension="MD_ORD",
                    unit_raw="md",
                    comparator=Comparator.EQ,
                    code_str=f"{mo:02d}-{d:02d}",
                    zone=zone,
                    table_id=table_id,
                    row=row,
                    col=col,
                )
            )
        extra_tokens.extend(
            [f"date:{iso}", f"ym:{y:04d}-{mo:02d}", f"md:{mo:02d}-{d:02d}", f"year:{y:04d}"]
        )

    # 1. Multi-granularity Dates & Temporal Expressions
    for m in _DATE_ISO_RE.finditer(text):
        _add_full_date(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(0), m.start(), m.end())

    for m in _DATE_VN_SLASH_RE.finditer(text):
        if not _overlaps(m.start(), m.end()):
            _add_full_date(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.group(0), m.start(), m.end())

    for m in _DATE_VN_TEXT_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        d, mo = int(m.group(1)), int(m.group(2))
        y_str = m.group(3)
        if y_str:
            _add_full_date(int(y_str), mo, d, m.group(0), m.start(), m.end())
        elif 1 <= mo <= 12 and 1 <= d <= 31:
            consumed_spans.append((m.start(), m.end()))
            values.append(
                NormalizedValue(
                    raw_text=m.group(0),
                    value=float(mo * 32 + d),
                    value_high=None,
                    dimension="MD_ORD",
                    unit_raw="md",
                    comparator=Comparator.EQ,
                    code_str=f"{mo:02d}-{d:02d}",
                    zone=zone,
                    table_id=table_id,
                    row=row,
                    col=col,
                )
            )
            extra_tokens.append(f"md:{mo:02d}-{d:02d}")

    for m in _DATE_SHORT_SLASH_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            consumed_spans.append((m.start(), m.end()))
            values.append(
                NormalizedValue(
                    raw_text=m.group(0),
                    value=float(mo * 32 + d),
                    value_high=None,
                    dimension="MD_ORD",
                    unit_raw="md",
                    comparator=Comparator.EQ,
                    code_str=f"{mo:02d}-{d:02d}",
                    zone=zone,
                    table_id=table_id,
                    row=row,
                    col=col,
                )
            )
            extra_tokens.append(f"md:{mo:02d}-{d:02d}")

    # 1b. Month+Year -> YM_ORD (exact y*12+m, NEVER downgraded to bare TIME_YEAR!)
    for ym_rgx in (_MONTH_YEAR_VN_RE, _MONTH_YEAR_SLASH_RE):
        for m in ym_rgx.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            mo, y = int(m.group(1)), int(m.group(2))
            if 1 <= mo <= 12:
                consumed_spans.append((m.start(), m.end()))
                extra_tokens.extend([f"ym:{y:04d}-{mo:02d}", f"year:{y:04d}"])
                values.append(
                    NormalizedValue(
                        raw_text=m.group(0),
                        value=float(y * 12 + mo),
                        value_high=None,
                        dimension="YM_ORD",
                        unit_raw="ym",
                        comparator=Comparator.EQ,
                        code_str=f"{y:04d}-{mo:02d}",
                        zone=zone,
                        table_id=table_id,
                        row=row,
                        col=col,
                    )
                )

    # 1c. Quarter+Year -> YQ_ORD (exact y*4+q)
    for m in _QUARTER_YEAR_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        q, y = int(m.group(1)), int(m.group(2))
        consumed_spans.append((m.start(), m.end()))
        extra_tokens.extend([f"yq:{y:04d}-q{q}", f"year:{y:04d}"])
        values.append(
            NormalizedValue(
                raw_text=m.group(0),
                value=float(y * 4 + q),
                value_high=None,
                dimension="YQ_ORD",
                unit_raw="yq",
                comparator=Comparator.EQ,
                code_str=f"{y:04d}-q{q}",
                zone=zone,
                table_id=table_id,
                row=row,
                col=col,
            )
        )

    # 2. Alphanumeric identifier codes (e.g. M1, WP-660, CS419, E5) — skip pure unit strings like 500mg
    for m in _CODE_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        code = m.group(1)
        low_code = code.lower()
        # Exclude common Vietnamese month/quarter shorthand already handled as equivalence or pure numbers
        if low_code in ("m2", "m3", "km2"):
            continue
        # Must start with letter(s) followed by digit(s) (true identifier code!)
        if re.fullmatch(r"[a-z]{1,6}[-_]?\d+[a-z0-9\-]*", low_code):
            consumed_spans.append((m.start(), m.end()))
            canonical_code = re.sub(r"[-_]+", "", low_code)
            values.append(
                NormalizedValue(
                    raw_text=code,
                    value=0.0,
                    value_high=None,
                    dimension="CODE",
                    unit_raw="code",
                    comparator=Comparator.EQ,
                    code_str=canonical_code,
                    zone=zone,
                    table_id=table_id,
                    row=row,
                    col=col,
                )
            )
            extra_tokens.append(f"code:{canonical_code}")

    # 3. Numeric ranges (e.g., "từ 30 đến 50 món", "20-30 triệu")
    for m in _RANGE_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        v1 = parse_vn_number(m.group(1))
        v2 = parse_vn_number(m.group(2))
        if v1 is None or v2 is None or v1 > v2:
            continue
        unit_raw = (m.group(3) or "").lower().strip()
        if unit_raw and unit_raw in UNIT_SPECS:
            dim, mult = UNIT_SPECS[unit_raw]
        elif inherited_unit is not None:
            dim, mult, unit_raw = inherited_unit
        else:
            dim, mult = "NUMBER", 1.0
        # Avoid capturing phone numbers or non-numeric dash IDs
        if v2 > 1e13:
            continue
        consumed_spans.append((m.start(), m.end()))
        values.append(
            NormalizedValue(
                raw_text=m.group(0),
                value=v1 * mult,
                value_high=v2 * mult,
                dimension=dim,
                unit_raw=unit_raw,
                comparator=Comparator.RANGE,
                zone=zone,
                table_id=table_id,
                row=row,
                col=col,
            )
        )

    # 4. Standalone / Comparator-prefixed numbers & years
    num_regex = _CMP_NUM_RE if parse_comparators else _DOC_NUM_RE
    for m in num_regex.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        cue = m.group(1)
        num_s = m.group(2)
        unit_raw = (m.group(3) or "").lower().strip()

        # Skip leading-zero identifier codes (e.g. '001', '002') and phone numbers from numeric matching
        if len(num_s) >= 2 and num_s.startswith("0") and "." not in num_s and "," not in num_s:
            continue

        val = parse_vn_number(num_s)
        if val is None or val > 1e15:
            continue

        # Detect 4-digit year (1900..2099) when no conflicting unit
        is_year = (
            not unit_raw
            and "." not in num_s
            and "," not in num_s
            and 1900 <= val <= 2099
            and (inherited_unit is None or inherited_unit[0] == "TIME_YEAR")
        )
        # Skip bare dimensionless ordinal/label numbers like "tháng 1", "quý 3", "bài thứ 10", "quận 1"
        if not is_year and not unit_raw and inherited_unit is None:
            prefix_ctx = text[max(0, m.start() - 18) : m.start()]
            if _ORDINAL_PREFIX_RE.search(prefix_ctx):
                continue
        if is_year:
            dim, mult, u_final = "TIME_YEAR", 1.0, "năm"
            extra_tokens.append(f"year:{int(val)}")
        elif unit_raw and unit_raw in UNIT_SPECS:
            dim, mult = UNIT_SPECS[unit_raw]
            u_final = unit_raw
        elif inherited_unit is not None:
            dim, mult, u_final = inherited_unit
        else:
            dim, mult, u_final = "NUMBER", 1.0, ""

        comp = _map_comparator(cue) if parse_comparators else Comparator.EQ
        consumed_spans.append((m.start(), m.end()))
        values.append(
            NormalizedValue(
                raw_text=m.group(0).strip(),
                value=val * mult,
                value_high=None,
                dimension=dim,
                unit_raw=u_final,
                comparator=comp,
                code_str=str(int(val)) if is_year else None,
                zone=zone,
                table_id=table_id,
                row=row,
                col=col,
            )
        )

    return values, extra_tokens
