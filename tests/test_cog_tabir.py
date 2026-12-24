"""Unit & integration tests for CoG-TabIR modules (serialization, fusion, HTML->MD, Kaggle notebook)."""

from __future__ import annotations

import json
import math
import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vn_table_ir.hybrid_fusion import (
    calibrate_convex_alpha_on_dev,
    calibrate_stage2_beta_on_dev,
    convex_score_fusion,
    fuse_stage1_stage2_candidates,
    reciprocal_rank_fusion,
)
from vn_table_ir.inverted_index import CoordinateInvertedIndex
from vn_table_ir.markdown_parser import MarkdownDocumentParser
from vn_table_ir.open_vitabqa_loader import html_table_to_markdown, table_array_to_markdown, table_dict_to_markdown
from vn_table_ir.query_processor import QueryProcessor
from vn_table_ir.table_serializer import (
    build_adaptive_native_markdown,
    build_row_focused_evidence,
    select_top_evidence_rows,
    serialize_schema_canonical,
)


def test_sct_rep_skips_stt_and_inherits_units_and_forward_fill():
    raw_doc = """Báo cáo doanh thu các dự án năm 2024:
| STT | Dự án | Doanh thu (VND) | Tần số (Hz) |
| --- | --- | --- | --- |
| 1 | Anpha | 1500000000 | 50 |
| 2 | | 200000000 | 60 |
| 3 | Beta | 500000000 | 50 |"""

    parser = MarkdownDocumentParser(enable_stub_forward_fill=True, enable_header_unit_inheritance=True)
    pd_doc = parser.parse("doc1", 0, raw_doc, title="Báo cáo")
    sct = serialize_schema_canonical(pd_doc, max_rows=10, max_chars=1600)

    # Leading STT column should be omitted from active schema & KV pairs
    assert "STT=" not in sct, f"Expected STT skipped, got:\n{sct}"
    # Forward-filled stub 'Anpha' should appear on Row 2
    assert "Dòng 2: Dự án=Anpha" in sct, f"Expected forward-filled stub in:\n{sct}"
    # Header units VND & Hz must be inherited onto bare numeric cells
    assert "1500000000 VND" in sct and "50 Hz" in sct, f"Expected inherited units in:\n{sct}"


def test_row_focused_evidence_and_symbolic_value_tags():
    rows_txt = "\n".join(
        [f"| {i} | Sp{i} | 100000 | 2024-01-01 |" for i in range(1, 10)]
        + ["| 10 | MayBomPro | 1500000000 | 2024-06-20 |"]
    )
    doc_txt = f"""Danh mục sản phẩm công nghiệp:
| STT | Tên sản phẩm | Giá (VND) | Ngày nhập |
| --- | --- | --- | --- |
{rows_txt}"""

    parser = MarkdownDocumentParser()
    pd_doc = parser.parse("d_target", 0, doc_txt)
    # Include distractor tables so rare value constraints (1.5 tỷ, 20/6) have realistic corpus ICF >= 1.2
    distractors = [
        parser.parse(
            f"d_dist_{k}",
            k,
            "| STT | Tên sản phẩm | Giá (VND) | Ngày nhập |\n| --- | --- | --- | --- |\n| 1 | Khác | 100000 | 2024-01-01 |",
        )
        for k in range(1, 6)
    ]
    idx = CoordinateInvertedIndex().build([pd_doc] + distractors, store_occurrences=True)
    qp = QueryProcessor(tokenizer=parser.tokenizer, vocab=set(idx.postings.keys()))

    # Test 1: Unit conversion (1.5 tỷ == 1500000000 VND) + short date (20/6 == 2024-06-20)
    plan_eq = qp.analyze("Sản phẩm có giá 1.5 tỷ đồng nhập ngày 20/6", query_id="q1")
    sel_rows, mc, tags = select_top_evidence_rows(pd_doc, idx, 0, plan_eq, top_m=2)
    assert sel_rows[0][1] == 9, f"Expected target row 9 selected #1, got {sel_rows}"
    assert any("KHỚP" in t and "dòng 10" in t for t in tags), f"Expected KHỚP tags, got {tags}"
    assert mc is not None and mc.best_row == 9

    phi_no_val, _, _ = build_row_focused_evidence(pd_doc, idx, 0, plan_eq, top_m=2, include_value_tags=False)
    phi_with_val, _, _ = build_row_focused_evidence(pd_doc, idx, 0, plan_eq, top_m=2, include_value_tags=True)
    assert "[Kiểm chứng giá trị:" not in phi_no_val
    assert "[Kiểm chứng giá trị:" in phi_with_val and "KHỚP" in phi_with_val
    assert "MayBomPro" in phi_with_val and len(phi_with_val) < len(doc_txt)

    # Test 2: Inequality failure emits explicit KHÔNG KHỚP tag
    plan_gt = qp.analyze("Sản phẩm có giá trên 5 tỷ đồng", query_id="q2")
    _, _, gt_tags = select_top_evidence_rows(pd_doc, idx, 0, plan_gt, top_m=2)
    assert any("KHÔNG KHỚP" in t for t in gt_tags), f"Expected KHÔNG KHỚP for > 5 tỷ, got {gt_tags}"

    # Test 3: AdaRow-MD preserves native Markdown, full outside_text, pulls answer row #1 under header,
    # keeps 100% rows on short budget and prunes cleanly on tight budget
    ada_full, _, _, st_full = build_adaptive_native_markdown(
        pd_doc, idx, 0, plan_eq, max_chars=2500, min_rows=3, include_value_tags=False
    )
    assert "| Tên sản phẩm | Giá (VND) | Ngày nhập |" in ada_full
    assert "STT" not in ada_full
    assert st_full["pruned_rows"] == 0 and st_full["kept_rows"] == 10
    # Verify target row MayBomPro was reordered right below '| --- |' separator
    lines = ada_full.splitlines()
    sep_ix = next(i for i, ln in enumerate(lines) if ln.startswith("| ---"))
    assert "MayBomPro" in lines[sep_ix + 1], f"Expected MayBomPro reordered #1, got: {lines[sep_ix + 1]}"

    ada_tight, _, _, st_tight = build_adaptive_native_markdown(
        pd_doc, idx, 0, plan_eq, max_chars=360, min_rows=3, include_value_tags=True
    )
    assert ada_tight.startswith("[Kiểm chứng giá trị:")
    assert "MayBomPro" in ada_tight
    assert st_tight["pruned_rows"] > 0 and "... (+" in ada_tight


def test_rrf_and_convex_fusion():
    sp = [("a", 10.0), ("b", 8.0), ("c", 5.0)]
    dn = [("b", 0.9), ("c", 0.7), ("d", 0.6)]

    rrf = reciprocal_rank_fusion([sp, dn], k=60, top_k=4)
    assert rrf[0][0] == "b"  # #2 sparse + #1 dense beats all others
    assert math.isclose(rrf[0][1], 1.0 / 62.0 + 1.0 / 61.0, rel_tol=1e-9)

    cx = convex_score_fusion(sp, dn, alpha=0.5, top_k=4)
    assert cx[0][0] == "b"

    alpha_opt, best_map, hist = calibrate_convex_alpha_on_dev(
        {"q1": sp}, {"q1": dn}, {"q1": {"b": 1}}, alphas=(0.0, 0.5, 1.0)
    )
    assert alpha_opt in (0.5, 1.0) and best_map == 1.0 and len(hist) == 3

    # Stage 1 + Stage 2 candidate-pool interpolation (strictly within Top-K, preserves tail)
    s1 = [("a", 10.0), ("b", 8.0), ("c", 5.0), ("tail_doc", 1.0)]
    s2 = [("b", 3.2), ("a", 0.1), ("c", -1.5), ("tail_doc", -999.0)]
    fused_s2 = fuse_stage1_stage2_candidates(s1, s2, candidate_k=3, beta=0.7)
    assert [d for d, _ in fused_s2[:3]][0] == "b"
    assert fused_s2[-1][0] == "tail_doc"

    beta_opt, beta_map, b_hist = calibrate_stage2_beta_on_dev(
        {"q1": s1}, {"q1": s2}, {"q1": {"b": 1}}, candidate_k=3, betas=(0.0, 0.5, 1.0)
    )
    assert beta_opt in (0.5, 1.0) and beta_map == 1.0 and len(b_hist) == 3


def test_open_vitabqa_html_to_markdown():
    html = """<table>
      <tr><th>Tỉnh</th><th>Dân số</th></tr>
      <tr><td>Hà Nội</td><td>8,5 triệu</td></tr>
      <tr><td>Đà Nẵng</td><td>1,2 triệu</td></tr>
    </table>"""
    md = html_table_to_markdown(html, title="Dân số Việt Nam")
    assert "| Tỉnh | Dân số |" in md and "| Hà Nội | 8,5 triệu |" in md

    md2 = table_dict_to_markdown([{"Năm": 2024, "GDP": "7%"}], title="Kinh tế")
    assert "| Năm | GDP |" in md2 and "| 2024 | 7% |" in md2

    md3 = table_array_to_markdown([["Country", "Gold"], ["Vietnam", "12"]], title="SEA Games")
    assert "| Country | Gold |" in md3 and "| Vietnam | 12 |" in md3

    # Test exact CSR lexical search helper (BGE-M3 sparse_linear.pt output format)
    from scipy import sparse as sp
    import numpy as np
    from vn_table_ir.dense_indexer import search_lexical_csr

    d_csr = sp.csr_matrix(np.array([[0.0, 2.0, 0.5], [1.5, 0.0, 3.0]], dtype=np.float32))
    q_csr = sp.csr_matrix(np.array([[1.0, 0.0, 2.0]], dtype=np.float32))
    lex_res = search_lexical_csr(q_csr, d_csr, ["q1"], ["d0", "d1"], top_k=2)
    assert lex_res["q1"][0][0] == "d1" and math.isclose(lex_res["q1"][0][1], 7.5, rel_tol=1e-5)

    # Ensure MarkdownDocumentParser parses the converted Markdown cleanly
    pd_doc = MarkdownDocumentParser().parse("ov1", 0, md)
    assert len(pd_doc.tables) == 1 and pd_doc.tables[0].num_rows == 2


def test_kaggle_notebook_and_scripts_syntax():
    nb_path = PROJECT_ROOT / "notebooks" / "CS419_CoG_TabIR_Kaggle_GPU.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 6
    assert all("cell_type" in c and "source" in c for c in nb["cells"])

    nb_hyb_path = PROJECT_ROOT / "notebooks" / "CS419_CoG_TabIR_Hybrid_MultiSeed_Kaggle.ipynb"
    nb_hyb = json.loads(nb_hyb_path.read_text(encoding="utf-8"))
    assert nb_hyb["nbformat"] == 4 and len(nb_hyb["cells"]) == 5
    assert all("cell_type" in c and "source" in c for c in nb_hyb["cells"])

    for rel in (
        "scripts/run_kaggle_gpu_experiments.py",
        "scripts/run_main_gpu_experiments.py",
        "scripts/run_qwen3_supplement.py",
        "scripts/run_pareto_context_experiment.py",
        "scripts/run_hybrid_multiseed_experiments.py",
        "src/vn_table_ir/table_serializer.py",
        "src/vn_table_ir/learned_row_selector.py",
        "src/vn_table_ir/hybrid_fusion.py",
        "src/vn_table_ir/dense_indexer.py",
        "src/vn_table_ir/open_vitabqa_loader.py",
        "src/vn_table_ir/evaluator.py",
    ):
        py_compile.compile(str(PROJECT_ROOT / rel), doraise=True)


def test_learned_row_selector_distillation_and_adarow():
    import numpy as np
    from vn_table_ir.learned_row_selector import (
        FEATURE_NAMES,
        LearnedRowSelector,
        extract_table_row_features,
    )

    doc_txt = """Danh mục thiết bị:
| STT | Sản phẩm | Giá (VND) | Ngày |
| --- | --- | --- | --- |
| 1 | A1 | 100000 | 2024-01-01 |
| 2 | A2 | 200000 | 2024-02-01 |
| 3 | MayBomPro | 1500000000 | 2024-06-20 |"""
    parser = MarkdownDocumentParser()
    pd_doc = parser.parse("d1", 0, doc_txt)
    idx = CoordinateInvertedIndex().build([pd_doc], store_occurrences=True)
    qp = QueryProcessor(tokenizer=parser.tokenizer, vocab=set(idx.postings.keys()))
    plan = qp.analyze("MayBomPro giá 1.5 tỷ ngày 20/6", query_id="q1")

    r_keys, feats = extract_table_row_features(pd_doc, idx, 0, plan)
    assert len(r_keys) == 3 and feats.shape == (3, len(FEATURE_NAMES))
    # Row 2 (MayBomPro) should have strictly higher stub/body/value features than Row 0
    assert feats[2, 0] > feats[0, 0] and feats[2, 9] > feats[0, 9]

    # Test Listwise KL distillation if torch is available
    try:
        import torch  # noqa: F401
    except ImportError:
        return

    rng = np.random.default_rng(7)
    true_w = np.array([2.5, 1.5, 0.8, 1.0, 0.7, 2.0, 0.0, -0.2, 0.9, 1.8], dtype=np.float32)
    synth_samples = []
    for _ in range(30):
        f_mat = rng.uniform(0.0, 1.0, size=(6, len(FEATURE_NAMES))).astype(np.float32)
        z_teach = (f_mat @ true_w).astype(np.float32)
        synth_samples.append((f_mat, z_teach))

    sel = LearnedRowSelector()
    summary = sel.fit_listwise_kl(synth_samples, temperature=1.0, epochs=80, seed=42)
    assert summary["final_kl_loss"] < summary["init_kl_loss"]
    assert summary["val_teacher_top1_agreement"] >= 0.75

    # Verify build_adaptive_native_markdown integrates LearnedRowSelector cleanly
    txt_l, _, _, st_l = build_adaptive_native_markdown(
        pd_doc, idx, 0, plan, max_chars=1500, min_rows=2, include_value_tags=False, row_selector=sel
    )
    assert "| Sản phẩm | Giá (VND) | Ngày |" in txt_l and "MayBomPro" in txt_l
    assert st_l["kept_rows"] == 3


def test_pure_pytorch_lora_inject_and_merge():
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return  # torch optional on pure-CPU local env

    from vn_table_ir.dense_indexer import _inject_pure_pytorch_lora, _merge_pure_pytorch_lora

    class _MiniSelfAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Linear(16, 16)
            self.key = nn.Linear(16, 16)
            self.value = nn.Linear(16, 16)

        def forward(self, x):
            return self.query(x) + self.key(x) + self.value(x)

    class _MiniEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_MiniSelfAttn(), _MiniSelfAttn()])
            self.classifier = nn.Linear(16, 1)

        def forward(self, x):
            for lyr in self.layers:
                x = lyr(x)
            return self.classifier(x)

    torch.manual_seed(0)
    m = _MiniEncoder()
    m, lora_cls, n_rep = _inject_pure_pytorch_lora(m, r=4, alpha=8, dropout=0.0)
    assert n_rep == 6, f"Expected 6 replaced Linear layers, got {n_rep}"

    # Verify base weights frozen, LoRA + classifier trainable
    trainable_names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert all(("lora_A" in n or "lora_B" in n or "classifier" in n) for n in trainable_names)
    assert any("lora_A" in n for n in trainable_names) and any("classifier" in n for n in trainable_names)

    # One backward step so lora_B becomes non-zero
    x = torch.randn(4, 16)
    loss = m(x).sum()
    loss.backward()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.add_(0.25)

    m.eval()
    with torch.no_grad():
        out_before = m(x).clone()
    m = _merge_pure_pytorch_lora(m, lora_cls)
    assert not any(isinstance(mod, lora_cls) for mod in m.modules())
    with torch.no_grad():
        out_after = m(x)
    assert torch.allclose(out_before, out_after, atol=1e-5), "Merged LoRA output mismatch!"


def test_hybrid_selector_and_holm_bonferroni():
    import numpy as np
    from vn_table_ir.evaluator import apply_holm_bonferroni
    from vn_table_ir.learned_row_selector import (
        FEATURE_NAMES,
        HYBRID_FEATURE_NAMES,
        LearnedRowSelector,
        append_semantic_row_features,
        extract_table_row_features,
    )

    assert len(FEATURE_NAMES) == 10 and len(HYBRID_FEATURE_NAMES) == 12
    assert LearnedRowSelector(in_dim=10).num_trainable_params == 396
    assert LearnedRowSelector(in_dim=12).num_trainable_params == 462

    # Holm-Bonferroni step-down exactness check
    raw_sigs = [
        {"name": "a", "t_pvalue": 0.001, "wilcoxon_pvalue": 0.002},
        {"name": "b", "t_pvalue": 0.020, "wilcoxon_pvalue": 0.030},
        {"name": "c", "t_pvalue": 0.040, "wilcoxon_pvalue": 0.060},
    ]
    adj = apply_holm_bonferroni(raw_sigs)
    assert math.isclose(adj[0]["t_pvalue_holm"], 0.003, rel_tol=1e-4)
    assert math.isclose(adj[1]["t_pvalue_holm"], 0.040, rel_tol=1e-4)
    assert math.isclose(adj[2]["t_pvalue_holm"], 0.040, rel_tol=1e-4)
    assert adj[0]["significance_holm"] == "**"
    assert adj[2]["significance_holm"] == "ns"

    # Backward-compatible load of 10-dim lexical selector checkpoint
    lex_ckpt = PROJECT_ROOT / "results" / "gpu_main" / "learned_row_selector.json"
    if lex_ckpt.exists():
        sel_lex = LearnedRowSelector.load(lex_ckpt)
        assert sel_lex.in_dim == 10 and sel_lex.num_trainable_params == 396

    # Hybrid 12-dim feature extraction + Semantic-Only & Hybrid AdaRow-MD promotion
    doc_txt = """Báo cáo doanh thu:
| STT | Khu vực | Doanh thu |
| --- | --- | --- |
| 1 | Miền Bắc | 10 tỷ |
| 2 | Miền Trung | 8 tỷ |
| 3 | Đồng bằng sông Cửu Long | 25 tỷ |"""
    parser = MarkdownDocumentParser()
    pd_doc = parser.parse("d_hyb", 0, doc_txt)
    idx = CoordinateInvertedIndex().build([pd_doc], store_occurrences=True)
    qp = QueryProcessor(tokenizer=parser.tokenizer, vocab=set(idx.postings.keys()))
    # Paraphrase query with ZERO lexical overlap with row 2 ("Miền Tây" -> "Đồng bằng sông Cửu Long")
    plan = qp.analyze("kết quả kinh doanh miền tây", query_id="q_para")

    r_keys, feats10 = extract_table_row_features(pd_doc, idx, 0, plan)
    cos_map = {(0, 0): 0.20, (0, 1): 0.15, (0, 2): 0.92}
    feats12 = append_semantic_row_features(feats10, [cos_map[k] for k in r_keys])
    assert feats12.shape == (3, 12) and feats12[2, 11] > 1.0

    # Semantic-Only mode must promote row 2 ("Đồng bằng sông Cửu Long") right after the header
    txt_sem, _, _, _ = build_adaptive_native_markdown(
        pd_doc, idx, 0, plan, max_chars=240, min_rows=1, row_sem_scores=cos_map, semantic_only=True
    )
    lines_sem = [ln for ln in txt_sem.splitlines() if ln.startswith("|")]
    assert "Đồng bằng sông Cửu Long" in lines_sem[2]

    # Hybrid 12-dim selector with positive weight on sem_row_zscore must also promote row 2
    sel_h = LearnedRowSelector(in_dim=12, feature_names=HYBRID_FEATURE_NAMES)
    sel_h.w_lin[11] = 2.0
    txt_hyb, _, _, _ = build_adaptive_native_markdown(
        pd_doc, idx, 0, plan, max_chars=240, min_rows=1, row_selector=sel_h, row_sem_scores=cos_map
    )
    lines_hyb = [ln for ln in txt_hyb.splitlines() if ln.startswith("|")]
    assert "Đồng bằng sông Cửu Long" in lines_hyb[2]


if __name__ == "__main__":
    test_sct_rep_skips_stt_and_inherits_units_and_forward_fill()
    test_row_focused_evidence_and_symbolic_value_tags()
    test_rrf_and_convex_fusion()
    test_open_vitabqa_html_to_markdown()
    test_kaggle_notebook_and_scripts_syntax()
    test_pure_pytorch_lora_inject_and_merge()
    test_learned_row_selector_distillation_and_adarow()
    test_hybrid_selector_and_holm_bonferroni()
    print("ALL CoG-TabIR TESTS PASSED 100%!")
