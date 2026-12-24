"""Interactive Explainable Search & IR Inspector Demo for CS419 (100% Real GN-TRVN Data).

Launch with:
    streamlit run app.py

Features:
  - Tab 1: Live Side-by-Side Search (Baseline vs TSV-BM25) on 100% Real GN-TRVN documents
    with 2D (row, col) HTML Table Highlighting, Unified Log-IDF/ICF Score Breakdown & Live Sliders.
  - Tab 2: 2-Index Comparison (Standard vs Coordinate/Positional Inverted Index) &
    Delta-Gap + Variable Byte Binary Bitstream Inspector.
  - Tab 3: Verified Experiment Dashboard (Cranfield + GN-TRVN, Significance Tests & 6 Charts).
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vn_table_ir.compression import (
    decode_posting_list,
    delta_encode,
    encode_posting_list,
    encode_standard_posting_list,
    raw_fixed_int32_size,
    raw_standard_int32_size,
)
from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.markdown_parser import extract_markdown_tables_raw
from vn_table_ir.models import (
    BM25FlatRetriever,
    BM25FRetriever,
    QueryLikelihoodRetriever,
    StructuredValueBM25FRetriever,
    SVVSMRetriever,
    VSMFlatRetriever,
)
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.schemas import COMPARATOR_SYMBOLS, SearchResult
from vn_table_ir.value_normalizer import has_numeric_aggregation_intent
from vn_table_ir.vn_tokenizer import VietnameseTokenizer


DEMO_DIR = PROJECT_ROOT / "data" / "demo_index"
RESULTS_DIR = PROJECT_ROOT / "results"


st.set_page_config(
    page_title="CS419 — Truy xuất Bảng Markdown Tiếng Việt (TSV-BM25)",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang nạp Chỉ mục Đảo Tọa độ nén Variable Byte (100% GN-TRVN)...")
def load_demo_engine():
    struct_idx = CoordinateInvertedIndex.load_compressed(DEMO_DIR / "struct_index")
    raw_idx = CoordinateInvertedIndex.load_compressed(DEMO_DIR / "raw_index")
    docs_store = json.loads((DEMO_DIR / "docs_store.json").read_text(encoding="utf-8"))
    demo_meta = json.loads((DEMO_DIR / "demo_meta.json").read_text(encoding="utf-8"))

    tok_struct = VietnameseTokenizer(
        use_compound_segmentation=True,
        use_equivalence_classes=True,
        remove_stopwords=True,
    )
    tok_raw = VietnameseTokenizer(
        use_compound_segmentation=False,
        use_equivalence_classes=False,
        remove_stopwords=True,
    )
    qp_struct = QueryProcessor(tokenizer=tok_struct, vocab=set(struct_idx.postings.keys()))
    qp_raw = QueryProcessor(tokenizer=tok_raw, vocab=set(raw_idx.postings.keys()))
    return struct_idx, raw_idx, docs_store, demo_meta, qp_struct, qp_raw


def render_highlighted_document_html(
    raw_text: str,
    best_tid: int = -1,
    best_row: int = -1,
    best_col: int = -1,
) -> str:
    """Render Markdown document with color-coded 2D structural highlights on (best_row, best_col)."""
    outside_text, tables_raw = extract_markdown_tables_raw(raw_text)
    parts: List[str] = []

    if outside_text:
        preview = outside_text[:400] + ("..." if len(outside_text) > 400 else "")
        parts.append(
            f"<div style='font-size:0.88rem;color:#334155;margin-bottom:8px;white-space:pre-wrap;'>"
            f"{html.escape(preview)}</div>"
        )

    for tid, (caption, headers, rows) in enumerate(tables_raw):
        is_active_tbl = tid == best_tid
        border_col = "#10B981" if is_active_tbl else "#CBD5E1"
        tbl_html = [
            f"<div style='overflow-x:auto;margin:6px 0 10px 0;border:2px solid {border_col};border-radius:8px;'>",
            "<table style='border-collapse:collapse;width:100%;font-size:0.84rem;'>",
            "<thead><tr>",
        ]
        for c_idx, h in enumerate(headers):
            if is_active_tbl and c_idx == best_col:
                bg, fg, weight = "#DBEAFE", "#1D4ED8", "700"
            else:
                bg, fg, weight = "#F1F5F9", "#0F172A", "600"
            tbl_html.append(
                f"<th style='background:{bg};color:{fg};font-weight:{weight};"
                f"padding:6px 8px;border:1px solid #CBD5E1;text-align:left;'>{html.escape(h)}</th>"
            )
        tbl_html.append("</tr></thead><tbody>")

        max_show_rows = 12
        row_indices = list(range(min(len(rows), max_show_rows)))
        if is_active_tbl and best_row >= max_show_rows and best_row < len(rows):
            row_indices[-1] = best_row

        for r_idx in row_indices:
            row = rows[r_idx]
            tbl_html.append("<tr>")
            for c_idx, cell in enumerate(row):
                if is_active_tbl and r_idx == best_row and c_idx == best_col:
                    bg, border, extra = "#D1FAE5", "2px solid #059669", "font-weight:700;color:#065F46;"
                elif is_active_tbl and r_idx == best_row:
                    bg, border, extra = "#FEF3C7", "1px solid #F59E0B", "color:#78350F;"
                elif is_active_tbl and c_idx == best_col:
                    bg, border, extra = "#EFF6FF", "1px solid #93C5FD", "color:#1E3A8A;"
                else:
                    bg, border, extra = "#FFFFFF", "1px solid #E2E8F0", "color:#1E293B;"
                tbl_html.append(
                    f"<td style='background:{bg};border:{border};padding:5px 8px;{extra}'>"
                    f"{html.escape(cell)}</td>"
                )
            tbl_html.append("</tr>")

        if len(rows) > max_show_rows:
            tbl_html.append(
                f"<tr><td colspan='{len(headers)}' style='text-align:center;font-style:italic;"
                f"color:#64748B;padding:4px;'>... ({len(rows) - max_show_rows} dòng khác) ...</td></tr>"
            )
        tbl_html.append("</tbody></table></div>")
        parts.append("".join(tbl_html))

    return "".join(parts)


def main() -> None:
    st.title("📊 Hệ thống Truy xuất Tài liệu Tiếng Việt chứa Bảng Markdown")
    st.caption(
        "CS419 — Truy xuất Thông tin (UIT) | 100% Dữ liệu thực tế GN-TRVN & Cranfield • Cấu trúc 2D • Đối sánh Giá trị • Chỉ mục Tọa độ nén Δ-gap + VByte"
    )

    if not (DEMO_DIR / "demo_meta.json").exists():
        st.error(
            f"Chưa tìm thấy Demo Index tại `{DEMO_DIR}`. Hãy chạy `python scripts/run_experiments.py` trước!"
        )
        return

    struct_idx, raw_idx, docs_store, demo_meta, qp_struct, qp_raw = load_demo_engine()
    tuned = demo_meta["tuned_params"]
    bm25f_cfg = demo_meta.get("bm25f_params", {"k1": 1.4, "zone_weights": [1.0, 2.5, 2.0, 1.3]})
    bm25_raw_cfg = demo_meta.get("bm25_raw_params", {"k1": 1.2, "b": 0.75})
    ql_mu = float(demo_meta.get("ql_mu", 800.0))
    idx_cmp = demo_meta["index_comparison"]

    with st.sidebar:
        st.header("⚙️ Cấu hình Trực tiếp")
        baseline_choice = st.selectbox(
            "Mô hình Baseline so sánh (cột trái):",
            ["BM25-Flat (Raw, Tuned)", "VSM-Flat (Raw)", "QL-Dirichlet (Raw, Tuned)", "BM25F (Tuned Zones)"],
            index=0,
        )
        proposed_choice = st.selectbox(
            "Mô hình Đề xuất (cột phải):",
            ["TSV-BM25 (+ICF-Val Full)", "TSV-VSM (Proposed-VSM)"],
            index=0,
        )
        top_k = st.slider("Top-K kết quả hiển thị", min_value=3, max_value=10, value=5)

        st.divider()
        st.subheader("🎛️ Hệ số Log-IDF/ICF (Tuned trên Dev)")
        lam_phr = st.slider("λ_phr (Cụm từ vị trí — Phrase-IDF)", 0.00, 0.80, float(tuned.get("lam_phr", 0.25)), 0.05)
        lam_row = st.slider("λ_row (Cấu trúc 2D — Row-BM25)", 0.00, 1.00, float(tuned.get("lam_row", 0.35)), 0.05)
        lam_val = st.slider("λ_val (Đối sánh giá trị — ICF-Val)", 0.00, 1.00, float(tuned.get("lam_val", 0.20)), 0.05)

        st.divider()
        st.metric("Tài liệu thật GN-TRVN (Demo)", f"{demo_meta['num_docs']:,}")
        st.metric(
            "Nén Coordinate Index (VByte)",
            f"-{idx_cmp['coordinate_index']['savings_vs_int32_pct']:.1f}% vs Int32",
        )
        st.metric(
            "Lossless Verification",
            "100% PASS" if idx_cmp["coordinate_index"]["lossless_verified"] else "FAIL",
        )

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Demo Truy xuất & Giải thích 2D",
            "🗂️ So sánh 2 Loại Chỉ mục & Nén VByte",
            "📈 Kết quả Thực nghiệm (Cranfield + GN-TRVN)",
        ]
    )

    # =====================================================================
    # TAB 1: LIVE SIDE-BY-SIDE SEARCH & 2D TABLE HIGHLIGHTING
    # =====================================================================
    with tab1:
        sample_list = demo_meta["sample_queries"]
        sample_labels = ["-- Tự nhập câu truy vấn --"] + [s["label"] for s in sample_list]
        picked = st.selectbox("Chọn câu truy vấn thực tế từ GN-TRVN Test:", sample_labels, index=1)

        default_q = ""
        gold_doc_id = None
        if picked != sample_labels[0]:
            picked_item = sample_list[sample_labels.index(picked) - 1]
            default_q = picked_item["query"]
            gold_doc_id = picked_item.get("target_doc_id")

        query_text = st.text_input(
            "Nhập câu truy vấn tiếng Việt:",
            value=default_q,
            placeholder="Nhập bất kỳ câu hỏi tìm kiếm bảng Markdown tiếng Việt nào...",
        )

        if query_text.strip():
            plan = qp_struct.analyze(query_text, query_id="live")

            with st.expander("🧠 Phân tích Câu truy vấn (Query Processor — Mục 4)", expanded=True):
                c1, c2, c3, c4 = st.columns([2.2, 1.5, 2.0, 1.0])
                with c1:
                    st.markdown("**Term sau Tách từ & Lớp tương đương:**")
                    st.code(", ".join(plan.tokens) if plan.tokens else "(trống)")
                with c2:
                    st.markdown("**Cụm từ liên tiếp (Positional):**")
                    ph_str = " | ".join(" ".join(p) for p in plan.phrases[:6])
                    st.code(ph_str if ph_str else "(không có)")
                with c3:
                    st.markdown("**Ràng buộc Giá trị & Đơn vị:**")
                    if plan.value_constraints:
                        vc_lines = [
                            f"{COMPARATOR_SYMBOLS[v.comparator]} {v.value:g}"
                            + (f"..{v.value_high:g}" if v.value_high is not None else "")
                            + f" [{v.dimension}] ('{v.raw_text}')"
                            for v in plan.value_constraints
                        ]
                        st.code("\n".join(vc_lines))
                    else:
                        st.code("(không có ràng buộc số)")
                with c4:
                    st.markdown("**Loại truy vấn:**")
                    st.info(f"`{plan.query_category}`")
                    if has_numeric_aggregation_intent(query_text):
                        st.success("Cực trị / Tổng hợp số")

            zw = tuple(bm25f_cfg["zone_weights"])
            k1_f = float(bm25f_cfg["k1"])

            if baseline_choice == "BM25-Flat (Raw, Tuned)":
                base_model = BM25FlatRetriever(raw_idx, qp_raw, k1=bm25_raw_cfg["k1"], b=bm25_raw_cfg["b"], name=baseline_choice)
            elif baseline_choice == "VSM-Flat (Raw)":
                base_model = VSMFlatRetriever(raw_idx, qp_raw, name=baseline_choice)
            elif baseline_choice == "QL-Dirichlet (Raw, Tuned)":
                base_model = QueryLikelihoodRetriever(raw_idx, qp_raw, mu=ql_mu, name=baseline_choice)
            else:
                base_model = BM25FRetriever(struct_idx, qp_struct, k1=k1_f, zone_weights=zw, name=baseline_choice)

            if proposed_choice == "TSV-BM25 (+ICF-Val Full)":
                prop_model = StructuredValueBM25FRetriever(
                    struct_idx,
                    qp_struct,
                    k1=k1_f,
                    zone_weights=zw,
                    lam_phr=lam_phr,
                    lam_row=lam_row,
                    lam_val=lam_val,
                    enable_phrase=True,
                    enable_row=True,
                    enable_value=True,
                    name=proposed_choice,
                )
            else:
                prop_model = SVVSMRetriever(
                    struct_idx,
                    qp_struct,
                    lam_phr=lam_phr,
                    lam_row=lam_row,
                    lam_val=lam_val,
                    name=proposed_choice,
                )

            t0 = time.perf_counter()
            base_res: List[SearchResult] = base_model.search(query_text, top_k=top_k, explain=True)
            base_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            prop_res: List[SearchResult] = prop_model.search(query_text, top_k=top_k, explain=True)
            prop_ms = (time.perf_counter() - t1) * 1000.0

            base_rank_map = {r.doc_id: r.rank for r in base_res}
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader(f"📄 {baseline_choice} ({base_ms:.1f} ms)")
                for r in base_res:
                    dinfo = docs_store.get(r.doc_id, {"title": "", "text": ""})
                    is_gold = " ✅ **ĐÚNG NHÃN GN-TRVN**" if (gold_doc_id and r.doc_id == gold_doc_id) else ""
                    with st.container(border=True):
                        st.markdown(f"**#{r.rank}** `{r.doc_id[:16]}` | Score: `{r.score:.4f}`{is_gold}")
                        st.markdown(render_highlighted_document_html(dinfo["text"]), unsafe_allow_html=True)

            with col_right:
                st.subheader(f"🚀 {proposed_choice} ({prop_ms:.1f} ms)")
                st.caption("🟦 Tiêu đề cột khớp | 🟨 Dòng hoạt động khớp | 🟩 **Ô giao điểm (row*, col*)**")
                for r in prop_res:
                    dinfo = docs_store.get(r.doc_id, {"title": "", "text": ""})
                    is_gold = " ✅ **ĐÚNG NHÃN GN-TRVN**" if (gold_doc_id and r.doc_id == gold_doc_id) else ""
                    prev_rk = base_rank_map.get(r.doc_id)
                    if prev_rk is None:
                        badge = "🆕 Mới lọt Top-K"
                    elif prev_rk > r.rank:
                        badge = f"🔺 +{prev_rk - r.rank} hạng"
                    elif prev_rk < r.rank:
                        badge = f"🔻 -{r.rank - prev_rk} hạng"
                    else:
                        badge = "➖ Giữ nguyên"

                    bd = r.breakdown
                    mc = bd.matched_cell if bd else None
                    with st.container(border=True):
                        st.markdown(f"**#{r.rank}** `{r.doc_id[:16]}` | **RSV: `{r.score:.4f}`** {badge}{is_gold}")
                        if bd:
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("BM25F (raw)", f"{bd.base_raw:.3f}")
                            m2.metric("Row-BM25 (2D)", f"{bd.struct_score:.3f}")
                            m3.metric("ICF-Val", f"{bd.value_score:.3f}")
                            m4.metric("Phrase-IDF", f"{bd.phrase_score:.3f}")
                            if mc and mc.matched_values:
                                st.success("Khớp giá trị & đơn vị: " + " ; ".join(mc.matched_values))

                        st.markdown(
                            render_highlighted_document_html(
                                dinfo["text"],
                                best_tid=mc.table_id if mc else -1,
                                best_row=mc.best_row if mc else -1,
                                best_col=mc.best_col if mc else -1,
                            ),
                            unsafe_allow_html=True,
                        )

    # =====================================================================
    # TAB 2: 2-INDEX COMPARISON & VBYTE INSPECTOR
    # =====================================================================
    with tab2:
        st.subheader("🗂️ So sánh 2 Loại Chỉ mục (Standard vs Coordinate/Positional) & Nén VByte")
        sample_terms = [t for t in ["doanh_thu", "khách_hàng", "công_suất", "tần_số", "date:2024-06-20", "tỷ_lệ"] if t in struct_idx.postings]
        term_in = st.text_input(
            "Nhập 1 Term thực tế trong từ điển GN-TRVN:",
            value=sample_terms[0] if sample_terms else next(iter(struct_idx.postings.keys())),
        ).strip().lower()

        if term_in in struct_idx.postings:
            plist = struct_idx.postings[term_in]
            std_raw = raw_standard_int32_size(plist)
            std_vb = encode_standard_posting_list(plist)
            crd_raw = raw_fixed_int32_size(plist)
            crd_vb = encode_posting_list(plist)
            lossless_ok = len(decode_posting_list(crd_vb)) == len(plist)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("df / cf / IDF", f"{struct_idx.df[term_in]} / {struct_idx.cf[term_in]} / {struct_idx.idf[term_in]:.3f}")
            c2.metric("Standard Index (VByte)", f"{len(std_vb):,}B (Raw {std_raw:,}B)")
            c3.metric("Coordinate Index (VByte)", f"{len(crd_vb):,}B (Raw {crd_raw:,}B)")
            c4.metric("Tiết kiệm Coordinate VByte", f"{(1 - len(crd_vb)/max(crd_raw,1))*100:.1f}% ({'Lossless ✓' if lossless_ok else 'ERR'})")

            doc_ids_preview = [p.doc_int_id for p in plist[:15]]
            st.code(
                f"docIDs gốc (15 đầu) : {doc_ids_preview}\n"
                f"Δ-gap               : {delta_encode(doc_ids_preview)}\n"
                f"Standard VByte Hex  : {std_vb[:28].hex(' ').upper()}\n"
                f"Coordinate VByte Hex: {crd_vb[:28].hex(' ').upper()}"
            )
            rows_tbl = [
                {
                    "doc_int_id": p.doc_int_id,
                    "doc_id": struct_idx.doc_ids[p.doc_int_id][:18],
                    "tf": p.tf,
                    "zone_tfs (Out/Hdr/Stub/Cell)": str(p.zone_tfs),
                    "Tọa độ (z, table, row, col, pos)": ", ".join(
                        f"({z},T{t},r{r},c{c},p{pos})" for z, t, r, c, pos in p.occurrences[:4]
                    ),
                }
                for p in plist[:15]
            ]
            st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True)
        else:
            st.warning(f"Term `{term_in}` không có trong từ điển Demo. Thử: {', '.join(sample_terms)}")

    # =====================================================================
    # TAB 3: VERIFIED BENCHMARK RESULTS (CRANFIELD + GN-TRVN)
    # =====================================================================
    with tab3:
        st.subheader("📈 Bảng Kết quả & Biểu đồ Chính thức (100% Dữ liệu thật)")
        gn_csv = RESULTS_DIR / "gntrvn_metrics.csv"
        cr_csv = RESULTS_DIR / "cranfield_metrics.csv"
        gn_json = RESULTS_DIR / "gntrvn_full_report.json"

        if cr_csv.exists():
            st.markdown("#### 1. Đánh giá Bắt buộc trên Bộ dữ liệu chuẩn Cranfield (1,400 docs, 225 queries)")
            st.dataframe(pd.read_csv(cr_csv), use_container_width=True)
        if gn_csv.exists():
            st.markdown("#### 2. Đánh giá Chính trên GN-TRVN (44,678 docs, 1,000 test queries — Ablation 1-biến/dòng)")
            st.dataframe(pd.read_csv(gn_csv), use_container_width=True)
        if gn_json.exists():
            rep = json.loads(gn_json.read_text(encoding="utf-8"))
            st.markdown("#### 3. Kiểm định Thống kê (Paired t-test & Wilcoxon Signed-Rank)")
            st.dataframe(pd.DataFrame(rep["significance_tests"]), use_container_width=True)

        fig_dir = RESULTS_DIR / "figures"
        if fig_dir.exists():
            st.markdown("#### 4. Bộ 6 Biểu đồ 300-DPI")
            figs = sorted(fig_dir.glob("*.png"))
            for i in range(0, len(figs), 2):
                cols = st.columns(2)
                for col, fp in zip(cols, figs[i : i + 2]):
                    col.image(str(fp), caption=fp.name, use_container_width=True)


if __name__ == "__main__":
    main()
