# CMS Policy RAG Pipeline

End-to-end preprocessing pipeline that transforms raw **CMS Medicare Coverage Database (MCD)** exports into a chunked, retrieval-ready corpus for embedding and RAG-based question answering over Medicare coverage policy.

## What It Does

Medicare coverage policy is spread across three interlinked document types published by CMS:

| Document Type | Scope | Example |
|---|---|---|
| **NCD** (National Coverage Determination) | Federal-level coverage rules | NCD 220.6 — PET for Oncologic Conditions |
| **LCD** (Local Coverage Determination) | Regional/contractor-level coverage criteria | LCD L35062 — MRI of the Brain |
| **Article** | Billing/coding guidance tied to an LCD or NCD | Modifier usage, ICD-10 code lists, revenue codes |

This pipeline ingests the raw CSV exports from the [CMS MCD download](https://www.cms.gov/medicare-coverage-database), cleans and normalizes the data, resolves cross-document linkages, and produces a unified text corpus ready for vector search.

## Pipeline Architecture

```
CMS Raw CSVs (NCD / LCD / Article zips)
        │
        ▼
┌──────────────────────────────────┐
│  Stage 1 — Preprocessing        │
│  ncd.py / lcd.py / article.py   │
│  • Parse dates, strip HTML      │
│  • Filter active, non-retired   │
│  • Join contractor/jurisdiction  │
│  • Build narrative summaries     │
│  • Resolve cross-doc links       │
└──────────┬───────────────────────┘
           │  ncd_final_table.csv
           │  lcd_final_table.csv
           │  article_final_table.csv
           ▼
┌──────────────────────────────────┐
│  Stage 2 — Graph Edges          │
│  policy_edges.py                │
│  • Explode related_* columns    │
│  • Directed edge table          │
│  • Deduplicate                  │
└──────────┬───────────────────────┘
           │  policy_edges.csv
           ▼
┌──────────────────────────────────┐
│  Stage 3 — Unified Corpus       │
│  unified_corpus.py              │
│  • Normalize doc_type/id/ver    │
│  • Single body_text column      │
└──────────┬───────────────────────┘
           │  policy_documents.csv
           ▼
┌──────────────────────────────────┐
│  Stage 4 — Chunking             │
│  chunk_corpus.py                │
│  • Sliding window (2500 chars)  │
│  • 250-char overlap             │
│  • Metadata preserved per chunk │
└──────────┬───────────────────────┘
           │  policy_chunks.csv
           ▼
     Ready for embedding / vector DB
```

## Repository Structure

```
cms-policy-rag/
├── src/
│   ├── preprocessing/          # Stage 1: raw CMS CSV → final tables
│   │   ├── ncd.py              #   National Coverage Determinations
│   │   ├── lcd.py              #   Local Coverage Determinations
│   │   └── article.py          #   Articles (billing/coding)
│   └── corpus/                 # Stages 2–4: final tables → retrieval corpus
│       ├── policy_edges.py     #   Document linkage graph
│       ├── unified_corpus.py   #   Merged document table
│       └── chunk_corpus.py     #   Text chunking for embeddings
├── data/                       # Place CMS raw CSVs here (git-ignored)
│   ├── current_ncd/            #   NCD zip contents
│   ├── current_lcd/            #   LCD zip contents
│   └── current_article/        #   Article zip contents
├── notebooks/                  # Exploration / analysis notebooks
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download CMS data

Download the three ZIP exports from the [CMS Medicare Coverage Database](https://www.cms.gov/medicare-coverage-database/downloads/downloaddb.aspx) and extract them into `data/`:

```
data/current_ncd/ncd_csv/          ← ncd_trkg.csv, ncd_bnft_ctgry_ref.csv, ...
data/current_lcd/current_lcd_csv/  ← lcd.csv, lcd_x_contractor.csv, ...
data/current_article/current_article_files/ ← article.csv, article_x_hcpc_code.csv, ...
```

### 3. Run the pipeline

Run each stage in order from the `data/` directory:

```bash
cd data

# Stage 1 — Preprocess each document type
python ../src/preprocessing/ncd.py
python ../src/preprocessing/lcd.py
python ../src/preprocessing/article.py

# Stage 2 — Build cross-document edges
python ../src/corpus/policy_edges.py

# Stage 3 — Merge into unified corpus
python ../src/corpus/unified_corpus.py

# Stage 4 — Chunk for embedding
python ../src/corpus/chunk_corpus.py
```

All outputs land in the working directory as CSVs (UTF-8 with BOM).

## Output Files

| File | Rows (approx.) | Description |
|---|---|---|
| `ncd_final_table.csv` | ~300 | One row per active (NCD_id, version) with narrative summary |
| `lcd_final_table.csv` | ~3,500 | One row per active (lcd_id, version) with HCPC codes, contractor detail |
| `article_final_table.csv` | ~9,000 | One row per active (article_id, version) with ICD-10, billing codes |
| `policy_edges.csv` | ~30,000 | Directed edges: (from_doc → to_doc) with type and version |
| `policy_documents.csv` | ~13,000 | Flat corpus — one `body_text` per document version |
| `policy_chunks.csv` | ~40,000 | Overlapping text chunks ready for embedding |

## Key Design Decisions

- **All CMS versions are kept**, not just "latest per id" — this preserves historical coverage changes for audit and temporal queries.
- **Cross-document links** use parallel semicolon-separated id/version columns (position-aligned), parsed into a proper edge table by `policy_edges.py`.
- **Contractor and jurisdiction data** is fully denormalized into each LCD/article row — contractor name, PTAN, jurisdiction states, DME region, and medical director info.
- **HTML stripping** handles CMS's inconsistent entity encoding (`&rsquo;`, `&#NNN;`, nested tags) with a shared `strip_html()` function.

## Data Source

All input data comes from the **CMS Medicare Coverage Database (MCD)**, a public dataset published by the Centers for Medicare & Medicaid Services. Download link: https://www.cms.gov/medicare-coverage-database

## License

MIT
