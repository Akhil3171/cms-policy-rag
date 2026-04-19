"""
Build a single long table of policy documents for retrieval / embedding.

Reads the three outputs of the preprocessors (same defaults as ``run_policy_edges``)
and writes one row per document version with a normalized key and the main narrative
field in ``body_text``.

Output: ``policy_documents.csv`` (UTF-8 with BOM) with columns::

    doc_type          'ncd' | 'lcd' | 'article'
    doc_id            int
    doc_version       int
    title             str
    body_text         lcd_summary | ncd_summary | article_summary
    coverage_level    str (NCD only; empty for LCD/article)
    article_type_name str (articles only; empty for NCD/LCD)

Run from the Medgemma directory after generating the final tables::

    python run_unified_corpus.py
    python run_unified_corpus.py --out my_documents.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_unified_corpus(
    ncd_csv: Path | str = "ncd_final_table.csv",
    lcd_csv: Path | str = "lcd_final_table.csv",
    article_csv: Path | str = "article_final_table.csv",
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []

    p = Path(ncd_csv)
    if p.is_file():
        ncd = pd.read_csv(p, dtype=str, keep_default_na=False)
        ncd["doc_type"] = "ncd"
        ncd["doc_id"] = pd.to_numeric(ncd["ncd_id"], errors="coerce").astype("Int64")
        ncd["doc_version"] = pd.to_numeric(ncd["ncd_version"], errors="coerce").astype("Int64")
        ncd["body_text"] = ncd["ncd_summary"].fillna("")
        ncd["coverage_level"] = ncd.get("coverage_level", pd.Series([""] * len(ncd))).fillna("")
        ncd["article_type_name"] = ""
        parts.append(
            ncd[
                [
                    "doc_type",
                    "doc_id",
                    "doc_version",
                    "title",
                    "body_text",
                    "coverage_level",
                    "article_type_name",
                ]
            ],
        )

    p = Path(lcd_csv)
    if p.is_file():
        lcd = pd.read_csv(p, dtype=str, keep_default_na=False)
        lcd["doc_type"] = "lcd"
        lcd["doc_id"] = pd.to_numeric(lcd["lcd_id"], errors="coerce").astype("Int64")
        lcd["doc_version"] = pd.to_numeric(lcd["lcd_version"], errors="coerce").astype("Int64")
        lcd["body_text"] = lcd["lcd_summary"].fillna("")
        lcd["coverage_level"] = ""
        lcd["article_type_name"] = ""
        parts.append(
            lcd[
                [
                    "doc_type",
                    "doc_id",
                    "doc_version",
                    "title",
                    "body_text",
                    "coverage_level",
                    "article_type_name",
                ]
            ],
        )

    p = Path(article_csv)
    if p.is_file():
        art = pd.read_csv(p, dtype=str, keep_default_na=False)
        art["doc_type"] = "article"
        art["doc_id"] = pd.to_numeric(art["article_id"], errors="coerce").astype("Int64")
        art["doc_version"] = pd.to_numeric(art["article_version"], errors="coerce").astype("Int64")
        art["body_text"] = art["article_summary"].fillna("")
        art["coverage_level"] = ""
        art["article_type_name"] = art.get("article_type_name", pd.Series([""] * len(art))).fillna("")
        parts.append(
            art[
                [
                    "doc_type",
                    "doc_id",
                    "doc_version",
                    "title",
                    "body_text",
                    "coverage_level",
                    "article_type_name",
                ]
            ],
        )

    if not parts:
        return pd.DataFrame(
            columns=[
                "doc_type",
                "doc_id",
                "doc_version",
                "title",
                "body_text",
                "coverage_level",
                "article_type_name",
            ],
        )
    return pd.concat(parts, ignore_index=True)


def run(out_csv: str | Path = "policy_documents.csv") -> pd.DataFrame:
    df = build_unified_corpus()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Unified corpus: {len(df)} rows -> {out_csv}")
    print(df["doc_type"].value_counts().to_string())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build policy_documents.csv for retrieval/embeddings.")
    ap.add_argument("--out", default="policy_documents.csv")
    ap.add_argument("--ncd", default="ncd_final_table.csv")
    ap.add_argument("--lcd", default="lcd_final_table.csv")
    ap.add_argument("--article", default="article_final_table.csv")
    args = ap.parse_args()
    df = build_unified_corpus(args.ncd, args.lcd, args.article)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Unified corpus: {len(df)} rows -> {args.out}")
    print(df["doc_type"].value_counts().to_string())
