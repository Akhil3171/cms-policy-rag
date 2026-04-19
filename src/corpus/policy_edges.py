"""
Policy graph edges from wide ``*_final_table.csv`` exports.

Purpose
-------
The NCD, LCD, and article preprocessors store outbound/inbound links as **parallel
semicolon-separated** columns (``related_*_ids`` and ``related_*_versions``). This module
turns those strings into a **long table**: one row per (document → related document)
pair, suitable for SQL joins, graph libraries, or deduplication without parsing strings.

Upstream files (run after ``run_ncd_preprocessing.py``, ``run_lcd_preprocessing.py``,
``run_article_preprocessing.py``)::

    ncd_final_table.csv
    lcd_final_table.csv
    article_final_table.csv

Output schema
-------------
Each output row is a **directed** edge whose **tail** is the document row in the source
CSV and whose **head** is a related id/version parsed from that row's ``related_*`` cells.

====================  ===========  ============================================
Column                Type         Meaning
====================  ===========  ============================================
from_doc_type         str          ``ncd`` | ``lcd`` | ``article`` (source row)
from_id               int          Primary id of the source document
from_version          int          Version of the source document
to_doc_type           str          Target document kind
to_id                 int          Target document id
to_version            int          Target document version
====================  ===========  ============================================

Semantics by source file
------------------------
* **NCD rows:** ``related_lcd_*`` / ``related_article_*`` list LCDs and articles that
  **cite** this NCD in CMS bridge tables (inbound to the NCD, but stored on the NCD row).
  Edges are emitted as ``ncd → lcd`` and ``ncd → article`` so the tail is the NCD you are
  indexing.

* **LCD rows:** ``related_ncd_*``, ``related_lcd_*`` (peer), ``related_article_*`` follow
  ``lcd_related_ncd_documents`` / ``lcd_related_documents``.

* **Article rows:** ``related_ncd_*``, ``related_lcd_*``, ``related_article_*`` follow
  ``article_related_ncd_documents`` / ``article_related_documents``.

Parsing rules
-------------
* Pairs are split on ``;``; position *i* in the id list matches position *i* in the
  version list.
* Mismatched lengths or non-numeric tokens are skipped for that column.
* CSVs are read with ``dtype=str`` and ``keep_default_na=False`` so empty cells stay
  empty, not ``NaN``.

Deduplication and reverse edges
---------------------------------
* Identical ``(from_*, to_*)`` rows are **dropped** (``drop_duplicates``).
* The same real-world relationship may still appear **twice** if both documents list
  each other; this script does **not** merge reciprocal pairs into one undirected edge.

CLI
---
::

    python run_policy_edges.py
    python run_policy_edges.py --out policy_edges.csv
    python run_policy_edges.py --ncd ncd_final_table.csv --lcd lcd_final_table.csv \\
        --article article_final_table.csv --out edges.csv

Programmatic use::

    from run_policy_edges import build_policy_edges, run
    df = build_policy_edges()
    # or
    run("policy_edges.csv")
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SEP = ";"


def _pairs(ids_s: str, vers_s: str) -> list[tuple[int, int]]:
    """
    Parse aligned semicolon-separated id and version strings into integer pairs.

    Returns an empty list if lengths differ, strings are empty, or parsing fails.
    """
    if pd.isna(ids_s) or pd.isna(vers_s):
        return []
    ids_s, vers_s = str(ids_s).strip(), str(vers_s).strip()
    if not ids_s or not vers_s or ids_s == "nan" or vers_s == "nan":
        return []
    ids = [x.strip() for x in ids_s.split(SEP) if x.strip()]
    vs = [x.strip() for x in vers_s.split(SEP) if x.strip()]
    if len(ids) != len(vs):
        return []
    out: list[tuple[int, int]] = []
    for a, b in zip(ids, vs):
        try:
            out.append((int(float(a)), int(float(b))))
        except (ValueError, TypeError):
            continue
    return out


def _edges_from_row(
    from_type: str,
    fid: int,
    fver: int,
    specs: list[tuple[str, str, str]],
    row: pd.Series,
) -> list[dict]:
    """
    Build edge dicts for one source document row.

    Parameters
    ----------
    from_type
        ``ncd``, ``lcd``, or ``article``.
    fid, fver
        Composite key of the source row.
    specs
        List of ``(to_doc_type, id_column_name, version_column_name)`` for that
        document type's wide table.
    row
        A single pandas Series (one row of the final table).
    """
    rows = []
    for to_type, id_col, ver_col in specs:
        pairs = _pairs(row.get(id_col, ""), row.get(ver_col, ""))
        for tid, tver in pairs:
            rows.append(
                {
                    "from_doc_type": from_type,
                    "from_id": fid,
                    "from_version": fver,
                    "to_doc_type": to_type,
                    "to_id": tid,
                    "to_version": tver,
                },
            )
    return rows


def build_policy_edges(
    ncd_csv: Path | str = "ncd_final_table.csv",
    lcd_csv: Path | str = "lcd_final_table.csv",
    article_csv: Path | str = "article_final_table.csv",
) -> pd.DataFrame:
    """
    Read the three final CSVs (if present) and return a deduplicated edge DataFrame.

    Missing input files are skipped; if none exist, returns an empty DataFrame with the
    standard column set.

    Parameters
    ----------
    ncd_csv, lcd_csv, article_csv
        Paths to the outputs of the three preprocessing scripts (defaults assume
        current working directory).
    """
    ncd_path, lcd_path, art_path = Path(ncd_csv), Path(lcd_csv), Path(article_csv)
    parts: list[pd.DataFrame] = []

    if ncd_path.is_file():
        ncd = pd.read_csv(ncd_path, dtype=str, keep_default_na=False)
        for _, row in ncd.iterrows():
            try:
                fid = int(float(row["ncd_id"]))
                fver = int(float(row["ncd_version"]))
            except (ValueError, KeyError, TypeError):
                continue
            parts.append(
                pd.DataFrame(
                    _edges_from_row(
                        "ncd",
                        fid,
                        fver,
                        [
                            ("lcd", "related_lcd_ids", "related_lcd_versions"),
                            ("article", "related_article_ids", "related_article_versions"),
                        ],
                        row,
                    ),
                ),
            )

    if lcd_path.is_file():
        lcd = pd.read_csv(lcd_path, dtype=str, keep_default_na=False)
        for _, row in lcd.iterrows():
            try:
                fid = int(float(row["lcd_id"]))
                fver = int(float(row["lcd_version"]))
            except (ValueError, KeyError, TypeError):
                continue
            parts.append(
                pd.DataFrame(
                    _edges_from_row(
                        "lcd",
                        fid,
                        fver,
                        [
                            ("ncd", "related_ncd_ids", "related_ncd_versions"),
                            ("lcd", "related_lcd_ids", "related_lcd_versions"),
                            ("article", "related_article_ids", "related_article_versions"),
                        ],
                        row,
                    ),
                ),
            )

    if art_path.is_file():
        art = pd.read_csv(art_path, dtype=str, keep_default_na=False)
        for _, row in art.iterrows():
            try:
                fid = int(float(row["article_id"]))
                fver = int(float(row["article_version"]))
            except (ValueError, KeyError, TypeError):
                continue
            parts.append(
                pd.DataFrame(
                    _edges_from_row(
                        "article",
                        fid,
                        fver,
                        [
                            ("ncd", "related_ncd_ids", "related_ncd_versions"),
                            ("lcd", "related_lcd_ids", "related_lcd_versions"),
                            ("article", "related_article_ids", "related_article_versions"),
                        ],
                        row,
                    ),
                ),
            )

    if not parts:
        return pd.DataFrame(
            columns=[
                "from_doc_type",
                "from_id",
                "from_version",
                "to_doc_type",
                "to_id",
                "to_version",
            ],
        )
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates().reset_index(drop=True)


def run(out_csv: str | Path = "policy_edges.csv") -> pd.DataFrame:
    """
    Build edges with default input paths, write ``out_csv`` (UTF-8 with BOM), print a short sample.
    """
    df = build_policy_edges()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Edges: {len(df)} rows -> {out_csv}")
    if len(df):
        print(df.head(5).to_string())
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Explode related_* columns from final tables into policy_edges.csv.",
    )
    p.add_argument("--out", default="policy_edges.csv", help="Output CSV path")
    p.add_argument("--ncd", default="ncd_final_table.csv", help="Path to ncd_final_table.csv")
    p.add_argument("--lcd", default="lcd_final_table.csv", help="Path to lcd_final_table.csv")
    p.add_argument("--article", default="article_final_table.csv", help="Path to article_final_table.csv")
    args = p.parse_args()
    df = build_policy_edges(args.ncd, args.lcd, args.article)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Edges: {len(df)} rows -> {args.out}")
    if len(df):
        print(df.head(8).to_string())
