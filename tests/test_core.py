"""Comprehensive unit & integration tests verifying every CS419 IR component on REAL data."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vn_table_ir.compression import (
    decode_docid_gaps_only,
    decode_posting_list,
    decode_standard_posting_list,
    delta_decode,
    delta_encode,
    encode_docid_gaps_only,
    encode_posting_list,
    encode_standard_posting_list,
    raw_fixed_int32_size,
    raw_standard_int32_size,
    vbyte_decode_list,
    vbyte_encode_list,
)
from vn_table_ir.data_loader import load_cranfield_benchmark
from vn_table_ir.en_tokenizer import EnglishTokenizer, PorterStemmer
from vn_table_ir.evaluator import (
    average_precision,
    evaluate_retriever,
    f1_set,
    ndcg_at_k,
    precision_set,
    recall_set,
)
from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.markdown_parser import MarkdownDocumentParser
from vn_table_ir.models import BM25FlatRetriever, StructuredValueBM25FRetriever, VSMFlatRetriever
from vn_table_ir.models.scoring_components import match_single_value
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.schemas import Comparator, ParsedDocument, Posting, Zone
from vn_table_ir.term_selector import TermSelector
from vn_table_ir.value_normalizer import extract_values_and_canonical_tokens, parse_vn_number
from vn_table_ir.vn_tokenizer import VietnameseTokenizer


def test_delta_vbyte_and_two_index_codecs():
    nums = [0, 1, 5, 127, 128, 129, 16383, 16384, 50000, 1234567]
    assert vbyte_decode_list(vbyte_encode_list(nums)) == nums

    doc_ids = [3, 15, 16, 200, 10500, 44677]
    assert delta_decode(delta_encode(doc_ids)) == doc_ids
    assert decode_docid_gaps_only(encode_docid_gaps_only(doc_ids)) == doc_ids

    postings = [
        Posting(doc_int_id=5, tf=2, zone_tfs=(0, 1, 1, 0), occurrences=[(1, 0, -1, 2, 0), (2, 0, 1, 0, 3)]),
        Posting(doc_int_id=12, tf=3, zone_tfs=(1, 0, 0, 2), occurrences=[(0, -1, -1, -1, 7), (3, 0, 2, 2, 1), (3, 0, 2, 2, 5)]),
        Posting(doc_int_id=900, tf=1, zone_tfs=(0, 0, 0, 1), occurrences=[(3, 1, 0, 4, 0)]),
    ]
    # Coordinate posting list lossless round-trip
    c_blob = encode_posting_list(postings)
    assert len(c_blob) < raw_fixed_int32_size(postings)
    restored = decode_posting_list(c_blob)
    assert [(a.doc_int_id, a.tf, a.zone_tfs, a.occurrences) for a in restored] == [
        (a.doc_int_id, a.tf, a.zone_tfs, a.occurrences) for a in postings
    ]

    # Standard posting list lossless round-trip
    s_blob = encode_standard_posting_list(postings)
    assert len(s_blob) < raw_standard_int32_size(postings)
    assert decode_standard_posting_list(s_blob) == [(5, 2), (12, 3), (900, 1)]


def test_value_normalizer_units_dates_and_ordinal_exclusion():
    assert parse_vn_number("1.500.000") == 1500000.0
    assert parse_vn_number("7,5") == 7.5

    # Unit equivalence: 1.5 tỷ == 1500 triệu, 500mg == 0.5 g, 1.2 kW == 1200 W
    v1, _ = extract_values_and_canonical_tokens("doanh thu 1.5 tỷ đồng")
    v2, _ = extract_values_and_canonical_tokens("1500 triệu đồng")
    assert v1[0].dimension == v2[0].dimension == "CURRENCY_VND"
    assert math.isclose(v1[0].value, v2[0].value, rel_tol=1e-6)

    m1, _ = extract_values_and_canonical_tokens("Paracetamol 500mg")
    m2, _ = extract_values_and_canonical_tokens("0.5 g")
    assert math.isclose(m1[0].value, m2[0].value, rel_tol=1e-6)

    # Date harmonization
    d1, t1 = extract_values_and_canonical_tokens("ngày 10 tháng 6 năm 2024")
    d2, t2 = extract_values_and_canonical_tokens("2024-06-10")
    assert d1[0].code_str == d2[0].code_str == "2024-06-10"
    assert "date:2024-06-10" in t1 and "date:2024-06-10" in t2

    # Ordinal/label exclusion: "tháng 1", "quý 3", "001" MUST NOT emit bare NUMBER: 1.0!
    ord_vals, _ = extract_values_and_canonical_tokens("từ tháng 1 đến tháng 7 năm 2024, mã 001", parse_comparators=True)
    bare_nums = [v for v in ord_vals if v.dimension == "NUMBER"]
    assert len(bare_nums) == 0, f"Unexpected bare ordinal numbers leaked: {bare_nums}"

    # Inequalities & ranges
    q_gt, _ = extract_values_and_canonical_tokens("số tiền trên 500,000 VND", parse_comparators=True)
    assert any(v.comparator == Comparator.GT and math.isclose(v.value, 500000.0) for v in q_gt)


def test_luhn_resolution_power_bell_curve():
    # Build synthetic frequency profile across 100 docs to check mathematical Luhn bell curve
    docs = []
    for i in range(100):
        toks = ["boilerplate_all"]  # df=100 (should get RP=0 and pruned!)
        if i == 0:
            toks.extend(["hapax_garbage"] * 20)  # df=1, cf=20 (must have LOW RP, NOT peak!)
        if i < 20:
            toks.append("mid_freq_concept")  # df=20 (informative mid-band -> HIGH RP!)
        docs.append(
            ParsedDocument(
                doc_id=f"d{i}",
                int_id=i,
                title="",
                raw_text="",
                outside_text="",
                outside_tokens=toks,
                zone_lengths={0: len(toks), 1: 0, 2: 0, 3: 0},
                total_tokens=len(toks),
            )
        )
    sel = TermSelector(min_df=2, max_df_ratio=0.45)
    rep = sel.fit(docs)
    assert "boilerplate_all" not in sel.selected_vocab
    assert "mid_freq_concept" in sel.selected_vocab
    # Mid-frequency concept MUST have strictly higher Luhn RP than df=1 hapax & df=100 boilerplate!
    rp_mid = sel.term_stats["mid_freq_concept"].resolution_power
    rp_hapax = sel.term_stats["hapax_garbage"].resolution_power
    rp_boiler = sel.term_stats["boilerplate_all"].resolution_power
    assert rp_mid > rp_hapax > rp_boiler
    assert len(rep.luhn_curve_bins) >= 2


def test_porter_stemmer_and_real_cranfield_smoke():
    ps = PorterStemmer()
    assert ps.stem("aerodynamics") == ps.stem("aerodynamic")
    assert ps.stem("investigations") == ps.stem("investigation")
    assert ps.stem("computing") == ps.stem("computed")

    bench = load_cranfield_benchmark()
    assert len(bench.docs) == 1400
    assert len(bench.test_queries) == 225

    tok = EnglishTokenizer(use_stemming=True, remove_stopwords=True)
    parsed = []
    for i, (did, title, body) in enumerate(bench.docs[:200]):
        toks = tok.tokenize(f"{title} {body}")
        parsed.append(
            ParsedDocument(
                doc_id=did,
                int_id=i,
                title=title,
                raw_text=body,
                outside_text=body,
                outside_tokens=toks,
                zone_lengths={0: len(toks), 1: 0, 2: 0, 3: 0},
                total_tokens=len(toks),
            )
        )
    idx = CoordinateInvertedIndex().build(parsed, store_occurrences=True)
    cmp = idx.compute_index_comparison(verify_sample=50)
    assert cmp["standard_index"]["lossless_verified"] is True
    assert cmp["coordinate_index"]["lossless_verified"] is True
    assert cmp["standard_index"]["vbyte_compressed_mb"] < cmp["coordinate_index"]["vbyte_compressed_mb"]

    with tempfile.TemporaryDirectory() as td:
        idx.save_compressed(Path(td) / "cran_idx")
        reloaded = CoordinateInvertedIndex.load_compressed(Path(td) / "cran_idx")
        assert reloaded.num_docs == 200
        assert len(reloaded.postings) == len(idx.postings)


def test_markdown_parser_and_end_to_end_retrieval_on_real_gntrvn_pattern():
    """Verify STT skipping, empty-stub forward-fill, header unit inheritance, and end-to-end search."""
    doc_a = """Dưới đây là bảng thông số kỹ thuật cho biến dòng:
| STT | Model | Dòng vào (A) | Tần số (Hz) | Công suất (W) |
| --- | --- | --- | --- | --- |
| 1 | M1 | 10 | 50 | 1100 |
| 2 | | 15 | 60 | 1650 |"""
    doc_b = """Dưới đây là bảng thông số kỹ thuật thiết bị khác:
| STT | Model | Dòng vào (A) | Tần số (Hz) | Công suất (W) |
| --- | --- | --- | --- | --- |
| 1 | M9 | 30 | 50 | 4500 |"""

    parser = MarkdownDocumentParser()
    p0 = parser.parse("real_like_1", 0, doc_a)
    p1 = parser.parse("real_like_2", 1, doc_b)

    tbl = p0.tables[0]
    assert tbl.stub_cols == [1]  # Skipped STT col 0
    assert tbl.rows[1][1] == "M1"  # Empty stub forward-filled from row 0
    assert tbl.body_cells[1][1].zone == Zone.ROW_STUB
    assert tbl.inferred_col_units.get(3) == "FREQ_HZ"
    assert tbl.inferred_col_units.get(4) == "POWER_W"

    idx = CoordinateInvertedIndex().build([p0, p1], store_occurrences=True)
    qp = QueryProcessor(tokenizer=parser.tokenizer, vocab=set(idx.postings.keys()))
    qrels = {"q1": {"real_like_1": 1}}
    queries = [("q1", "Tần số 50 Hz và công suất 1100 W của model M1 là bao nhiêu?", "value_numeric")]

    for model in (
        VSMFlatRetriever(idx, qp),
        BM25FlatRetriever(idx, qp),
        StructuredValueBM25FRetriever(idx, qp),
    ):
        ev = evaluate_retriever(model, queries, qrels, top_k=5)
        assert ev.metrics["MAP"] == 1.0


def test_trec_full_result_metrics():
    rel = {"d1": 4, "d2": 3, "d3": 1}
    ranked_ideal = ["d1", "d2", "d3", "d4", "d5"]
    assert math.isclose(ndcg_at_k(ranked_ideal, rel, 5), 1.0)
    assert math.isclose(precision_set(ranked_ideal, rel), 0.6)
    assert math.isclose(recall_set(ranked_ideal, rel), 1.0)
    assert math.isclose(f1_set(ranked_ideal, rel), 0.75)
    assert math.isclose(average_precision(ranked_ideal, rel), 1.0)


def test_multigranular_temporal_and_strict_type_safety():
    # Document full ISO date must project DATE_ORD, YM_ORD, and MD_ORD
    d_vals, d_toks = extract_values_and_canonical_tokens("Ngày giao hàng 2024-06-20", parse_comparators=False)
    d_dims = {v.dimension for v in d_vals}
    assert {"DATE_ORD", "YM_ORD", "MD_ORD"}.issubset(d_dims), f"Missing temporal projections: {d_dims}"
    assert "date:2024-06-20" in d_toks and "ym:2024-06" in d_toks and "md:06-20" in d_toks

    # Short VN date DD/MM -> MD_ORD
    q_md, _ = extract_values_and_canonical_tokens("doanh thu ngày 20/6", parse_comparators=True)
    md_items = [v for v in q_md if v.dimension == "MD_ORD"]
    assert len(md_items) == 1 and math.isclose(md_items[0].value, 6 * 32 + 20)
    assert any(match_single_value(md_items[0], dv) == 1.0 for dv in d_vals)

    # Month + Year -> YM_ORD (never bare TIME_YEAR!)
    q_ym, _ = extract_values_and_canonical_tokens("báo cáo tháng 6 năm 2024", parse_comparators=True)
    ym_items = [v for v in q_ym if v.dimension == "YM_ORD"]
    assert len(ym_items) == 1 and math.isclose(ym_items[0].value, 2024 * 12 + 6)
    assert not any(v.dimension == "TIME_YEAR" for v in q_ym)
    assert any(match_single_value(ym_items[0], dv) == 1.0 for dv in d_vals)

    # Quarter + Year -> YQ_ORD
    q_yq, _ = extract_values_and_canonical_tokens("tăng trưởng Q2/2024", parse_comparators=True)
    yq_items = [v for v in q_yq if v.dimension == "YQ_ORD"]
    assert len(yq_items) == 1 and math.isclose(yq_items[0].value, 2024 * 4 + 2)

    # Strict type safety: currency inequality MUST NOT match bare NUMBER; duration MUST NOT match bare NUMBER
    q_cur, _ = extract_values_and_canonical_tokens("mức lương dưới 12,000,000 VND", parse_comparators=True)
    d_bare, _ = extract_values_and_canonical_tokens("điểm 25", parse_comparators=False)
    assert q_cur and d_bare
    assert match_single_value(q_cur[0], d_bare[0]) == 0.0

    q_dur, _ = extract_values_and_canonical_tokens("thời hạn 4 tháng", parse_comparators=True)
    d_bare2, _ = extract_values_and_canonical_tokens("số lượng 120", parse_comparators=False)
    assert q_dur and d_bare2
    assert match_single_value(q_dur[0], d_bare2[0]) == 0.0


def test_atomic_vn_segmentation():
    tok = VietnameseTokenizer(use_compound_segmentation=True, use_equivalence_classes=False, remove_stopwords=True)
    t1 = tok.tokenize("Tên Khách Hàng")
    assert "khách_hàng" in t1, f"Expected atomic 'khách_hàng', got {t1}"
    t2 = tok.tokenize("Tổng lợi nhuận sau thuế")
    assert "lợi_nhuận_sau_thuế" in t2, f"Expected fixed idiom 'lợi_nhuận_sau_thuế', got {t2}"


def test_icf_monotonicity_and_row_bm25_beats_cross_row_distractor():
    # Doc 0: Same row matches BOTH entity "an_pha" AND rare value "777000" (VND)
    same_row = """Bảng doanh thu dự án:
| Dự án | Doanh thu (VND) | Ghi chú |
| --- | --- | --- |
| Anpha | 777000 | hoàn thành |
| Beta | 100000 | đang làm |"""
    # Doc 1: Cross-row trap — "an_pha" in row 0, "777000" in row 1!
    cross_row = """Bảng doanh thu dự án:
| Dự án | Doanh thu (VND) | Ghi chú |
| --- | --- | --- |
| Anpha | 100000 | hoàn thành |
| Beta | 777000 | đang làm |"""
    # Distractors containing common value 100000 VND so ICF(777000) > ICF(100000)
    distractors = [
        f"""Bảng doanh thu dự án:
| Dự án | Doanh thu (VND) | Ghi chú |
| --- | --- | --- |
| Gamma{i} | 100000 | đang làm |"""
        for i in range(10)
    ]

    parser = MarkdownDocumentParser()
    docs = [parser.parse("same", 0, same_row), parser.parse("cross", 1, cross_row)]
    for i, txt in enumerate(distractors, start=2):
        docs.append(parser.parse(f"dist_{i}", i, txt))

    idx = CoordinateInvertedIndex().build(docs, store_occurrences=True)
    qp = QueryProcessor(tokenizer=parser.tokenizer, vocab=set(idx.postings.keys()))

    q_rare, _ = extract_values_and_canonical_tokens("777000 VND", parse_comparators=True)
    q_common, _ = extract_values_and_canonical_tokens("100000 VND", parse_comparators=True)
    icf_rare = idx.compute_value_icf(q_rare[0])
    icf_common = idx.compute_value_icf(q_common[0])
    assert icf_rare > icf_common, f"Expected ICF(rare)={icf_rare:.3f} > ICF(common)={icf_common:.3f}"

    model = StructuredValueBM25FRetriever(
        idx, qp, lam_phr=0.25, lam_row=0.45, lam_val=0.25, enable_phrase=True, enable_row=True, enable_value=True
    )
    res = model.search("Doanh thu dự án Anpha 777000 VND", top_k=3, explain=True)
    assert res[0].doc_id == "same", f"TSV-BM25 should rank same-row match #1, got {[r.doc_id for r in res]}"
    assert res[0].score > res[1].score


if __name__ == "__main__":
    test_delta_vbyte_and_two_index_codecs()
    test_value_normalizer_units_dates_and_ordinal_exclusion()
    test_luhn_resolution_power_bell_curve()
    test_porter_stemmer_and_real_cranfield_smoke()
    test_markdown_parser_and_end_to_end_retrieval_on_real_gntrvn_pattern()
    test_trec_full_result_metrics()
    test_multigranular_temporal_and_strict_type_safety()
    test_atomic_vn_segmentation()
    test_icf_monotonicity_and_row_bm25_beats_cross_row_distractor()
    print("ALL CORE & REAL-DATA TESTS PASSED 100%!")
