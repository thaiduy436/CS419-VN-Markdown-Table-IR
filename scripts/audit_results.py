"""Print comprehensive verified summary across all CPU & GPU experimental suites."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def main() -> None:
    res = Path(__file__).resolve().parent.parent / "results"
    gn = json.loads((res / "gntrvn_full_report.json").read_text(encoding="utf-8"))

    print("=== 1. MANDATORY CRANFIELD BENCHMARK (1,400 docs, 225 queries) ===")
    cdf = pd.read_csv(res / "cranfield_metrics.csv")
    print(cdf[["Model", "MAP", "P", "R", "F1", "NDCG@10", "Avg_Ret", "Mean_ms"]].to_string(index=False))

    print("\n=== 2. 2-INDEX COMPARISON ON GN-TRVN (44,678 docs) ===")
    for k in ("standard_index", "coordinate_index"):
        d = gn["index_comparison"][k]
        print(
            f"  {d['index_type']:52s} | Raw={d['raw_int32_mb']:.2f}MB -> VByte={d['vbyte_compressed_mb']:.2f}MB "
            f"(-{d['savings_vs_int32_pct']:.1f}%, Lossless={d['lossless_verified']})"
        )

    print("\n=== 3. GN-TRVN CPU 10-MODEL COMPARISON (1,000 Uniform Test queries) ===")
    gdf = pd.read_csv(res / "gntrvn_metrics.csv")
    cols = [c for c in ("Model", "MAP", "P", "R", "F1", "P@1", "R@5", "R@10", "NDCG@10", "Mean_ms") if c in gdf.columns]
    print(gdf[cols].to_string(index=False))

    ann_p = res / "gpu_ann_ablation" / "cog_tabir_full_report.json"
    if ann_p.exists():
        ann = json.loads(ann_p.read_text(encoding="utf-8"))
        print("\n=== 4. FAISS VECTOR INDEX BENCHMARK (44,678 x 1,024) ===")
        print(pd.DataFrame(ann["faiss_ivf_vs_hnsw"])[["index_type", "param", "mean_ms", "p95_ms", "recall_at_10_vs_flat"]].to_string(index=False))

    main_p = res / "gpu_main" / "cog_tabir_master_report.json"
    if main_p.exists():
        mg = json.loads(main_p.read_text(encoding="utf-8"))
        print("\n=== 5. FULL 35,791-QUERY POPULATION VERIFICATION (Official ICISN 8,936 docs) ===")
        for item in mg.get("full_35k_population_verification", []):
            x = item["icisn_8936"]
            print(f"  {x['model']:28s} | Hit@1={x['Hit@1']*100:.2f}% | Hit@5={x['Hit@5']*100:.2f}% | Hit@10={x['Hit@10']*100:.2f}% | Hit@20={x['Hit@20']*100:.2f}%")
        print("\n=== 6. GN-TRVN HEADLINE MODELS (44.6K & 8.9K) ===")
        df44 = pd.DataFrame(mg["gntrvn_44k_summary"])
        keep = [
            "P-BM25F (+Phrase-IDF)",
            "Dense: bge-m3 Dense (1024)",
            "Hybrid: bge-m3 3-Way (D+L+ColBERT) [ACL24]",
            "Dense: GreenNode-VN-V1 [ICISN #1] (1024)",
            "CoG-TabIR ZS (Learned-AdaRow-MD + S1)",
            "CoG-TabIR LoRA (Learned-AdaRow-MD + S1)",
            "CoG-TabIR + GreenNode-VN S1 (LoRA Learned-AdaRow-MD)",
        ]
        print(df44[df44["Model"].isin(keep)][["Model", "MAP", "Long512_MAP", "P@1", "R@10", "NDCG@10"]].to_string(index=False))

    q3_p = res / "gpu_qwen3" / "qwen3_supplement_report.json"
    if q3_p.exists():
        q3 = json.loads(q3_p.read_text(encoding="utf-8"))
        print("\n=== 7. QWEN3-0.6B CROSS-BACKBONE HIGHLIGHTS (GN-TRVN 44.6K, FeTaQA, NQ-Tables) ===")
        for lbl, tbl in [
            ("GN-TRVN 44.6K", q3["gntrvn_qwen3"]["gntrvn_44k_summary"]),
            ("FeTaQA 2K", q3["fetaqa_qwen3"]["summary_table"]),
            ("NQ-Tables 169.9K", q3["nqtables_qwen3"]["summary_table"]),
        ]:
            df_t = pd.DataFrame(tbl)
            best = df_t.sort_values("MAP", ascending=False).iloc[0]
            print(f"  [{lbl:16s}] Best={best['Model']:56s} | MAP={best['MAP']:.4f} | Long>512={best['Long512_MAP']:.4f} | NDCG@10={best['NDCG@10']:.4f}")

    par_p = res / "gpu_pareto" / "pareto_master_report.json"
    if par_p.exists():
        par = json.loads(par_p.read_text(encoding="utf-8"))
        print("\n=== 8. PARETO ACCURACY VS LATENCY (512 / 1024 / 2048 ORACLE) ===")
        dfp = pd.DataFrame(
            par["gntrvn_pareto"]["bge_pareto"]
            + par["gntrvn_pareto"]["qwen3_pareto"]
            + par["nqtables_pareto"]["bge_pareto_long512"]
        )
        print(dfp[["backbone", "variant", "mean_tokens", "wall_ms_per_q", "speedup_vs_raw2048", "MAP", "MAP_plus_S1"]].to_string(index=False))


if __name__ == "__main__":
    main()
