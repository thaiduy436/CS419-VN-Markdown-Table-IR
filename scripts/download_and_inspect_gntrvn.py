"""Download and inspect GreenNode/GreenNode-Table-Markdown-Retrieval-VN (GN-TRVN).

Uses huggingface_hub directly (avoiding datasets 'default' mixed-format bug) to save
corpus, queries, and qrels cleanly into data/raw/gntrvn/ as parquet files,
then writes dataset_meta.json with sample rows and schema info.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "gntrvn"
DATASET_ID = "GreenNode/GreenNode-Table-Markdown-Retrieval-VN"


def load_table_file(local_path: Path) -> pd.DataFrame:
    suffix = local_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(local_path)
    if suffix in (".jsonl", ".json"):
        return pd.read_json(local_path, lines=(suffix == ".jsonl"))
    if suffix == ".tsv":
        return pd.read_csv(local_path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(local_path)
    raise ValueError(f"Unsupported file format: {local_path}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    print("Repo files on Hugging Face:")
    for f in repo_files:
        print(" ", f)

    summary = {"dataset_id": DATASET_ID, "repo_files": repo_files, "splits": {}}

    # Target files: corpus, queries, qrels
    for rel_path in repo_files:
        lower = rel_path.lower()
        if not any(lower.endswith(ext) for ext in (".parquet", ".jsonl", ".tsv", ".csv")):
            continue
        if lower.startswith("."):
            continue

        print(f"\nDownloading {rel_path} ...")
        local_file = Path(
            hf_hub_download(repo_id=DATASET_ID, filename=rel_path, repo_type="dataset")
        )
        df = load_table_file(local_file)

        # Normalize output filename
        clean_name = rel_path.replace("/", "_").rsplit(".", 1)[0] + ".parquet"
        out_path = DATA_DIR / clean_name
        df.to_parquet(out_path, index=False)
        print(f"  -> {len(df)} rows, cols={list(df.columns)} -> saved {out_path.name}")

        sample_rows = []
        for idx in range(min(3, len(df))):
            row = df.iloc[idx].to_dict()
            sample_rows.append(
                {
                    k: (v[:350] + "..." if isinstance(v, str) and len(v) > 350 else (v.item() if hasattr(v, "item") else v))
                    for k, v in row.items()
                }
            )
        summary["splits"][clean_name] = {
            "source_file": rel_path,
            "num_rows": int(len(df)),
            "columns": list(df.columns),
            "samples": sample_rows,
        }

    meta_path = DATA_DIR / "dataset_meta.json"
    meta_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved metadata summary to {meta_path}")


if __name__ == "__main__":
    main()
