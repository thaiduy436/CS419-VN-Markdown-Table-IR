"""Publication-Quality 300-DPI Visualization Suite for CS419 Report & Presentation Slides (Huy).

Generates 6 focused, non-redundant charts aligned 1-to-1 with the 5 CS419 grading sections:
  1. fig1_model_comparison.png            — GN-TRVN Full 2-Paradigm Comparison (MAP, F1, P@1, NDCG@10)
  2. fig2_ablation_ladder.png             — Unconfounded 1-Variable-Per-Step Ablation Ladder
  3. fig3_query_category_breakdown.png    — Query-Type Breakdown (text_only / structural / value_numeric)
  4. fig4_cranfield_benchmark.png         — Mandatory Cranfield Benchmark (MAP, P, R, F1, NDCG@10)
  5. fig5_index_comparison_and_latency.png — Standard vs Coordinate Inverted Index Storage & Latency
  6. fig6_luhn_rp_and_gridsearch.png      — Empirical Luhn Resolution Power Bell Curve & Dev Grid Search
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8


PALETTE_MODELS = {
    "VSM-Flat (Raw)": "#94A3B8",
    "QL-Dirichlet (Raw, Tuned)": "#64748B",
    "BM25-Flat (Raw, Tuned)": "#475569",
    "BM25-Flat + TermSel (Ch.2)": "#38BDF8",
    "VSM-Field": "#818CF8",
    "TSV-VSM (Proposed-VSM)": "#6366F1",
    "BM25F (Tuned Zones)": "#0EA5E9",
    "P-BM25F (+Phrase-IDF)": "#0284C7",
    "RP-BM25F (+Row-BM25 2D)": "#D97706",
    "TSV-BM25 (+ICF-Val Full)": "#E11D48",
}


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path, title_suffix: str = "") -> None:
    metrics = ["MAP", "F1", "P@1", "NDCG@10"]
    models = results_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.19

    fig, ax = plt.subplots(figsize=(14.0, 6.0), dpi=300)
    colors = ["#0284C7", "#16A34A", "#7C3AED", "#E11D48"]

    for idx, (m, col) in enumerate(zip(metrics, colors)):
        vals = results_df[m].values
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=m, color=col, alpha=0.92, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90,
                fontweight="bold" if m in ("MAP", "NDCG@10") else "normal",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=24, ha="right", fontsize=9.0)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0, min(1.08, float(results_df[metrics].values.max()) + 0.14))
    ax.set_title(
        f"So sánh Toàn diện 2 Họ Mô hình (VSM vs Xác suất/LM) trên GN-TRVN {title_suffix}",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ablation_ladder(results_df: pd.DataFrame, out_path: Path) -> None:
    ladder_names = [
        "BM25-Flat (Raw, Tuned)",
        "BM25-Flat + TermSel (Ch.2)",
        "BM25F (Tuned Zones)",
        "P-BM25F (+Phrase-IDF)",
        "RP-BM25F (+Row-BM25 2D)",
        "TSV-BM25 (+ICF-Val Full)",
    ]
    sub = results_df[results_df["Model"].isin(ladder_names)].copy()
    sub["order"] = sub["Model"].apply(lambda m: ladder_names.index(m))
    sub = sub.sort_values("order")

    labels = [
        "1. BM25-Flat\n(Raw, Tuned)",
        "2. +TermSel\n(Atomic-VN + RP)",
        "3. +BM25F\n(4 Zones)",
        "4. +Phrase-IDF\n(P-BM25F)",
        "5. +Row-BM25 2D\n(RP-BM25F)",
        "6. +ICF-Val\n(TSV-BM25)",
    ]
    ndcg = sub["NDCG@10"].values
    map_v = sub["MAP"].values
    p1 = sub["P@1"].values

    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)

    ax.plot(x, ndcg, marker="o", linewidth=2.8, markersize=9, color="#E11D48", label="NDCG@10")
    ax.plot(x, map_v, marker="s", linewidth=2.4, markersize=8, color="#0284C7", label="MAP (Full)")
    ax.plot(x, p1, marker="^", linewidth=2.4, markersize=8, color="#16A34A", label="P@1")

    for i in range(len(sub)):
        delta_str = f" (+{(ndcg[i]-ndcg[0])*100:.1f}pt)" if i > 0 else ""
        ax.annotate(
            f"{ndcg[i]:.4f}{delta_str}",
            (x[i], ndcg[i]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#BE123C",
        )
        ax.annotate(
            f"{map_v[i]:.4f}",
            (x[i], map_v[i]),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.0,
            color="#0369A1",
        )
        ax.annotate(
            f"{p1[i]:.4f}",
            (x[i], p1[i]),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=8.0,
            color="#15803D",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels[: len(sub)], fontsize=9.2)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ymin = max(0.0, float(min(p1.min(), map_v.min(), ndcg.min())) - 0.06)
    ymax = min(1.05, float(ndcg.max()) + 0.08)
    ax.set_ylim(ymin, ymax)
    ax.set_title(
        "Ablation Study (1 Yếu tố / Bước): Đóng góp Tích lũy Không trộn biến trên GN-TRVN",
        fontsize=12.0,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_query_category_breakdown(
    eval_map: Dict[str, Dict[str, Dict[str, float]]],
    out_path: Path,
) -> None:
    cats = ["text_only", "structural", "value_numeric"]
    cat_labels = {
        "text_only": "Thuần văn bản\n(text_only)",
        "structural": "Cấu trúc dòng–cột\n(structural)",
        "value_numeric": "Giá trị số / Ngày / Đơn vị\n(value_numeric)",
    }
    focus_models = [
        "VSM-Flat (Raw)",
        "BM25-Flat (Raw, Tuned)",
        "BM25F (Tuned Zones)",
        "TSV-VSM (Proposed-VSM)",
        "TSV-BM25 (+ICF-Val Full)",
    ]
    present = [m for m in focus_models if m in eval_map]

    x = np.arange(len(cats))
    w = 0.15
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)

    for idx, mname in enumerate(present):
        vals = [eval_map[mname].get(c, {}).get("MAP", 0.0) for c in cats]
        offset = (idx - (len(present) - 1) / 2.0) * w
        bars = ax.bar(
            x + offset,
            vals,
            w,
            label=mname,
            color=PALETTE_MODELS.get(mname, "#64748B"),
            edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([cat_labels[c] for c in cats], fontsize=10)
    ax.set_ylabel("MAP (Full Ranked)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Phân rã Hiệu quả theo Loại Câu truy vấn trên GN-TRVN Test (MAP)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, ncol=3, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_cranfield_benchmark(cran_df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["MAP", "P", "R", "F1", "NDCG@10"]
    models = cran_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.15

    fig, ax = plt.subplots(figsize=(13.0, 5.6), dpi=300)
    colors = ["#0284C7", "#10B981", "#F59E0B", "#E11D48", "#7C3AED"]
    for idx, (m, col) in enumerate(zip(metrics, colors)):
        vals = cran_df[m].values
        offset = (idx - 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=m, color=col, alpha=0.92, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right", fontsize=9.2)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0, min(1.05, float(cran_df[metrics].values.max()) + 0.15))
    ax.set_title(
        "Đánh giá Bắt buộc trên Ngữ liệu Chuẩn Cranfield (1,400 docs, 225 queries — MAP, P, R, F1 & NDCG@10)",
        fontsize=11.6,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, ncol=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_index_comparison_and_latency(
    idx_cmp: Dict,
    results_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    std = idx_cmp["standard_index"]
    crd = idx_cmp["coordinate_index"]

    categories = ["Standard Inverted\nIndex (docID, tf)", "Coordinate/Positional\nIndex (2D + pos)"]
    raw_mb = [std["raw_int32_mb"], crd["raw_int32_mb"]]
    vbyte_mb = [std["vbyte_compressed_mb"], crd["vbyte_compressed_mb"]]

    x = np.arange(len(categories))
    w = 0.34
    b1 = ax1.bar(x - w / 2, raw_mb, w, label="Raw Int32 (Chưa nén)", color="#3B82F6", edgecolor="white")
    b2 = ax1.bar(x + w / 2, vbyte_mb, w, label="Δ-gap + Variable Byte", color="#10B981", edgecolor="white")

    for bar, val in zip(b1, raw_mb):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + max(raw_mb) * 0.02, f"{val:.1f} MB", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, val, sav in zip(b2, vbyte_mb, [std["savings_vs_int32_pct"], crd["savings_vs_int32_pct"]]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + max(raw_mb) * 0.02, f"{val:.1f} MB\n(-{sav:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#047857")

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9.8)
    ax1.set_ylabel("Dung lượng Chỉ mục (MB)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(raw_mb) * 1.24)
    ax1.set_title("So sánh 2 Loại Chỉ mục & Nén Δ-gap + VByte (44,678 docs)", fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=True, loc="upper left")

    # Right panel: Query latency across models (Mean & P95 ms)
    models = results_df["Model"].tolist()
    y = np.arange(len(models))
    mean_ms = results_df["Mean_ms"].values
    p95_ms = results_df["P95_ms"].values

    ax2.barh(y + 0.18, mean_ms, height=0.34, color="#0EA5E9", label="Trung bình (ms)")
    ax2.barh(y - 0.18, p95_ms, height=0.34, color="#F97316", alpha=0.85, label="P95 (ms)")
    for i, p_v in enumerate(p95_ms):
        ax2.text(p_v + max(p95_ms) * 0.015, y[i] - 0.18, f"{p_v:.1f}", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(models, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Thời gian xử lý truy vấn (ms / query)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, max(p95_ms) * 1.22)
    ax2.set_title("Độ trễ Truy vấn Thực tế (Mean vs P95)", fontsize=10.8, fontweight="bold")
    ax2.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_luhn_rp_and_grid(
    term_report: Dict,
    grid_records: List[Dict],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1), dpi=300)

    # Left panel: Real empirical Luhn Word's Resolution Power bell curve across log10(df)
    bins = term_report.get("luhn_curve_bins", [])
    if bins:
        xs = [b["log10_df"] for b in bins]
        ys = [b["mean_rp"] for b in bins]
        counts = [b["term_count"] for b in bins]

        ax1.plot(xs, ys, marker="o", linewidth=2.6, markersize=8, color="#0284C7", label="Độ phân biệt TB — RP(t)")
        ax1.fill_between(xs, ys, alpha=0.16, color="#38BDF8")

        # Mark lower cutoff (min_df=2) and upper boilerplate cutoff (max_df=0.45*N)
        min_x = math.log10(max(term_report["min_df"], 1))
        max_x = math.log10(max(term_report["max_df_ratio"] * term_report["num_docs"], 2))
        ax1.axvline(min_x, color="#EF4444", linestyle="--", linewidth=1.6, label=f"Ngưỡng dưới (df={term_report['min_df']})")
        ax1.axvline(max_x, color="#DC2626", linestyle=":", linewidth=1.8, label=f"Ngưỡng trên ({term_report['max_df_ratio']*100:.0f}% N)")

        for x_v, y_v, c_v in zip(xs, ys, counts):
            ax1.annotate(f"{y_v:.1f}", (x_v, y_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8)

        ax1.set_xlabel("log10(Document Frequency)", fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Word's Resolution Power — RP(t)", fontsize=10.5, fontweight="bold")
        ax1.set_ylim(0, max(ys) * 1.22)
        ax1.set_title(
            f"Đường cong Luhn Thực nghiệm (GN-TRVN: giữ {term_report['retention_ratio']*100:.1f}% từ điển)",
            fontsize=10.6,
            fontweight="bold",
        )
        ax1.legend(frameon=True, loc="upper right", fontsize=8.0)

    # Right panel: Dev-set Grid Search Heatmap over (lam_row, lam_val)
    if grid_records:
        gdf = pd.DataFrame(grid_records)
        piv = gdf.pivot_table(index="lam_row", columns="lam_val", values="dev_map", aggfunc="max")
        sns.heatmap(
            piv,
            annot=True,
            fmt=".4f",
            cmap="YlOrRd",
            ax=ax2,
            cbar_kws={"label": "Dev MAP (Full)"},
        )
        ax2.set_xlabel("λ_val (Đối sánh giá trị ICF-Val)", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("λ_row (Cấu trúc 2D Row-BM25)", fontsize=10.5, fontweight="bold")
        ax2.set_title(
            "Tinh chỉnh Tham số TSV-BM25 trên Tập Validation (Dev)",
            fontsize=10.8,
            fontweight="bold",
        )
    else:
        ax2.text(0.5, 0.5, "No Grid Search Data", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
