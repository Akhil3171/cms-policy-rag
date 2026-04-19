"""
Split ``policy_documents.csv`` into overlapping text chunks for embedding / vector DB.

Reads unified corpus from ``run_unified_corpus.py`` and writes ``policy_chunks.csv`` with
one row per chunk. Metadata columns are copied from the parent document so filters
(e.g. doc_type, article_type_name) still apply at chunk level.

Usage::

    python run_chunk_corpus.py
    python run_chunk_corpus.py --chunk-size 3000 --overlap 300 --out policy_chunks.csv

Chunking uses a character sliding window (no extra dependencies). Tune ``--chunk-size``
and ``--overlap`` for your embedding model context limits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Non-empty chunks via sliding character windows; overlap avoids cutting mid-thought at boundaries."""
    if text is None or not str(text).strip():
        return []
    s = str(text).strip()
    if chunk_size <= 0:
        return [s]
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 5)
    chunks: list[str] = []
    start = 0
    n = len(s)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(s[start:end])
        if end >= n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def build_chunks(
    documents_csv: Path | str = "policy_documents.csv",
    chunk_size: int = 2500,
    overlap: int = 250,
) -> pd.DataFrame:
    path = Path(documents_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run run_unified_corpus.py first.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows: list[dict] = []
    for _, r in df.iterrows():
        body = r.get("body_text", "") or ""
        parts = chunk_text(body, chunk_size, overlap)
        for i, chunk in enumerate(parts):
            dt = r.get("doc_type", "")
            did = r.get("doc_id", "")
            dv = r.get("doc_version", "")
            rows.append(
                {
                    "chunk_key": f"{dt}_{did}_{dv}_{i}",
                    "doc_type": dt,
                    "doc_id": did,
                    "doc_version": dv,
                    "chunk_index": i,
                    "n_chunks": len(parts),
                    "title": r.get("title", ""),
                    "chunk_text": chunk,
                    "coverage_level": r.get("coverage_level", ""),
                    "article_type_name": r.get("article_type_name", ""),
                },
            )
    return pd.DataFrame(rows)


def run(
    out_csv: str | Path = "policy_chunks.csv",
    documents_csv: str | Path = "policy_documents.csv",
    chunk_size: int = 2500,
    overlap: int = 250,
) -> pd.DataFrame:
    ch = build_chunks(documents_csv, chunk_size, overlap)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    ch.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Chunks: {len(ch)} rows from {documents_csv} -> {out_csv}")
    print(ch["doc_type"].value_counts().to_string())
    return ch


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build policy_chunks.csv for embedding.")
    ap.add_argument("--in", dest="documents_csv", default="policy_documents.csv")
    ap.add_argument("--out", default="policy_chunks.csv")
    ap.add_argument("--chunk-size", type=int, default=2500)
    ap.add_argument("--overlap", type=int, default=250)
    args = ap.parse_args()
    run(args.out, args.documents_csv, args.chunk_size, args.overlap)
