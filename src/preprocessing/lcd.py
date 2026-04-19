"""
LCD preprocessing — CMS MCD LCD export.

Output: lcd_final_table.csv with
  lcd_id, lcd_version, title, lcd_summary, hcpc_codes_detail, contractor_details,
  plus six join columns (semicolon-aligned ids/versions; empty string if none):
  related_ncd_ids / related_ncd_versions, related_lcd_ids / related_lcd_versions (peer LCDs),
  related_article_ids / related_article_versions.
  (ncd_final_table.csv omits related_ncd_* because each row is the NCD; LCD rows need related_ncd_* for cited NCDs.)
  Every filtered CMS version is kept, not “latest only” per lcd_id.

Rules: filter LCDs first; inner-join bridges to filtered keys; single contractor -> primary
jurisdiction else contractor_jurisdiction; strip_html aligned with article/NCD.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_LCD = r"current_lcd\current_lcd_csv"
ENC = "latin1"
LINK_SEP = ";"


def _sorted_unique_pairs_strs(pairs: list[tuple[int, int]]) -> tuple[str, str]:
    if not pairs:
        return "", ""
    norm: list[tuple[int, int]] = []
    for a, b in pairs:
        try:
            norm.append((int(a), int(b)))
        except (TypeError, ValueError):
            continue
    if not norm:
        return "", ""
    norm = sorted(set(norm), key=lambda t: (t[0], t[1]))
    return LINK_SEP.join(str(t[0]) for t in norm), LINK_SEP.join(str(t[1]) for t in norm)


def strip_html(text):
    if pd.isna(text):
        return "Not Available"
    text = re.sub(r"<br\s*/?>", "\n", str(text))
    text = re.sub(r"<[^>]+>", "", text)
    for ent, rep in [
        ("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
        ("&rsquo;", "'"), ("&ldquo;", '"'), ("&rdquo;", '"'), ("&lsquo;", "'"),
        ("&ndash;", "-"), ("&mdash;", "-"),
    ]:
        text = text.replace(ent, rep)
    text = re.sub(r"&#\d+;", "", text)
    text = re.sub(r"&[a-zA-Z]+;", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return "Not Available" if text.upper() == "N/A" or text == "" else text


def clean_val(v):
    s = str(v)
    if s in ("nan", "NaT", "None", "", "Not Available"):
        return "Not Available"
    if "." in s and s.replace(".", "").replace("-", "").isdigit():
        try:
            return str(int(float(s)))
        except (ValueError, OverflowError):
            pass
    return s


def _lcd_related_ncd_table(lcd_keys: pd.DataFrame, base: Path) -> pd.DataFrame:
    empty = lcd_keys[["lcd_id", "lcd_version"]].assign(
        related_ncd_ids="",
        related_ncd_versions="",
    )
    p = base / "lcd_related_ncd_documents.csv"
    if not p.is_file():
        return empty
    df = pd.read_csv(p, encoding=ENC).merge(lcd_keys, on=["lcd_id", "lcd_version"], how="inner")
    df["_r_ncd"] = pd.to_numeric(df["r_ncd_id"], errors="coerce").fillna(0).astype(int)
    df = df[df["_r_ncd"] != 0].copy()
    if df.empty:
        return empty

    def _ncd_pairs(sub: pd.DataFrame) -> pd.Series:
        pairs = list(
            zip(
                sub["_r_ncd"].astype(int),
                pd.to_numeric(sub["r_ncd_version"], errors="coerce").fillna(0).astype(int),
            ),
        )
        ids, vers = _sorted_unique_pairs_strs(pairs)
        return pd.Series({"related_ncd_ids": ids, "related_ncd_versions": vers})

    core = (
        df.groupby(["lcd_id", "lcd_version"], group_keys=False)
        .apply(_ncd_pairs)
        .reset_index()
    )
    return lcd_keys.merge(core, on=["lcd_id", "lcd_version"], how="left").fillna(
        {"related_ncd_ids": "", "related_ncd_versions": ""},
    )


def _lcd_peer_article_crosswalk(lcd_keys: pd.DataFrame, base: Path) -> pd.DataFrame:
    """Peer LCDs (r_lcd_id) and related articles (r_article_id) from lcd_related_documents."""
    empty = lcd_keys[["lcd_id", "lcd_version"]].assign(
        related_lcd_ids="",
        related_lcd_versions="",
        related_article_ids="",
        related_article_versions="",
    )
    p = base / "lcd_related_documents.csv"
    if not p.is_file():
        return empty
    df = pd.read_csv(p, encoding=ENC).merge(lcd_keys, on=["lcd_id", "lcd_version"], how="inner")
    if df.empty:
        return empty

    def _row_peer(r) -> tuple[int, int] | None:
        lid = r.get("r_lcd_id")
        if pd.isna(lid) or str(lid).strip() in ("", "nan", "None"):
            return None
        try:
            i = int(float(lid))
            lv = r.get("r_lcd_version")
            v = int(float(lv)) if pd.notna(lv) and str(lv).strip() not in ("", "nan", "None") else 0
            return (i, v)
        except (ValueError, TypeError):
            return None

    def _row_art(r) -> tuple[int, int] | None:
        aid = r.get("r_article_id")
        if pd.isna(aid) or str(aid).strip() in ("", "nan", "None"):
            return None
        try:
            i = int(float(aid))
            av = r.get("r_article_version")
            v = int(float(av)) if pd.notna(av) and str(av).strip() not in ("", "nan", "None") else 0
            return (i, v)
        except (ValueError, TypeError):
            return None

    rows = []
    for (lid, lv), sub in df.groupby(["lcd_id", "lcd_version"]):
        peer: list[tuple[int, int]] = []
        arts: list[tuple[int, int]] = []
        for _, r in sub.iterrows():
            pp = _row_peer(r)
            if pp:
                peer.append(pp)
            ap = _row_art(r)
            if ap:
                arts.append(ap)
        pid, pver = _sorted_unique_pairs_strs(peer)
        aid, aver = _sorted_unique_pairs_strs(arts)
        rows.append(
            {
                "lcd_id": lid,
                "lcd_version": lv,
                "related_lcd_ids": pid,
                "related_lcd_versions": pver,
                "related_article_ids": aid,
                "related_article_versions": aver,
            },
        )
    out = pd.DataFrame(rows)
    return lcd_keys.merge(out, on=["lcd_id", "lcd_version"], how="left").fillna(
        {
            "related_lcd_ids": "",
            "related_lcd_versions": "",
            "related_article_ids": "",
            "related_article_versions": "",
        },
    )


def build_lcd_final(base_lcd: str | Path = BASE_LCD) -> pd.DataFrame:
    base = Path(base_lcd)
    # ── Load ──
    lcd = pd.read_csv(base / 'lcd.csv', encoding=ENC)
    lcd_future_retire = pd.read_csv(base / 'lcd_future_retire.csv', encoding=ENC)
    lcd_x_contractor = pd.read_csv(base / 'lcd_x_contractor.csv', encoding=ENC)
    contractor = pd.read_csv(base / 'contractor.csv', encoding=ENC)
    contractor_jurisdiction = pd.read_csv(base / 'contractor_jurisdiction.csv', encoding=ENC)
    contractor_type_lookup = pd.read_csv(base / 'contractor_type_lookup.csv', encoding=ENC)
    contractor_oversight = pd.read_csv(base / 'contractor_oversight.csv', encoding=ENC)
    state_lookup = pd.read_csv(base / 'state_lookup.csv', encoding=ENC)
    dmerc_region_lookup = pd.read_csv(base / 'dmerc_region_lookup.csv', encoding=ENC)
    region_lookup = pd.read_csv(base / 'region_lookup.csv', encoding=ENC)
    lcd_x_primary_jurisdiction = pd.read_csv(base / 'lcd_x_primary_jurisdiction.csv', encoding=ENC)
    lcd_x_hcpc_code = pd.read_csv(base / 'lcd_x_hcpc_code.csv', encoding=ENC)
    print('All LCD CSVs loaded.')

    # ── Parse dates on lcd (before stripping object columns) ──
    date_cols = [
        'orig_det_eff_date', 'ent_det_end_date', 'rev_eff_date', 'rev_end_date',
        'comment_start_dt', 'comment_end_dt', 'notice_start_dt', 'last_reviewed_on',
        'last_updated', 'notice_end_dt', 'date_retired', 'draft_released_date',
        'mcd_publish_date',
    ]
    for c in date_cols:
        if c in lcd.columns:
            lcd[c] = pd.to_datetime(lcd[c], errors='coerce').dt.date

    str_cols = [c for c in lcd.select_dtypes(include=['object', 'string']).columns if c not in date_cols]
    for col in str_cols:
        lcd[col] = lcd[col].apply(strip_html)
    print(f'Cleaned {len(str_cols)} text columns on lcd.')

    # ── Filter LCD rows (Final, active, not retired, future retire, ICD-10) ──
    filtered = lcd[lcd['display_id'].isna()].copy()
    print(f'Final only (display_id NA):     {len(filtered)}')
    filtered = filtered[filtered['status'] == 'A']
    print(f'Active (status == A):           {len(filtered)}')
    filtered = filtered[filtered['date_retired'].isna()]
    print(f'Not retired:                    {len(filtered)}')
    future_ids = lcd_future_retire[
        pd.to_datetime(lcd_future_retire['retire_dt'], errors='coerce') <= datetime.now()
    ]['lcd_id'].unique()
    filtered = filtered[~filtered['lcd_id'].isin(future_ids)]
    print(f'Excl. future-retired:           {len(filtered)}')
    if 'icd10_doc' in filtered.columns:
        filtered = filtered[filtered['icd10_doc'] == 'Y']
        print(f'ICD-10 only:                    {len(filtered)}')

    null_cols = [c for c in filtered.columns if filtered[c].isna().mean() == 1.0]
    filtered.drop(columns=null_cols, inplace=True)
    single_val_cols = [c for c in filtered.columns if filtered[c].nunique() <= 1]
    filtered.drop(columns=single_val_cols, inplace=True)
    print(f'Dropped {len(null_cols)} all-null, {len(single_val_cols)} single-value columns.')

    filtered['effective_from'] = filtered['rev_eff_date'].where(
        filtered['rev_eff_date'].notna(), filtered['last_updated'])

    lcd_keys = filtered[['lcd_id', 'lcd_version']].drop_duplicates()
    assert lcd_keys.duplicated().sum() == 0

    # Restrict bridge tables to filtered LCD keys only
    lcd_x_contractor_f = lcd_x_contractor.merge(lcd_keys, on=['lcd_id', 'lcd_version'], how='inner')
    lcd_x_hcpc_code_f = lcd_x_hcpc_code.merge(lcd_keys, on=['lcd_id', 'lcd_version'], how='inner')
    lcd_x_primary_f = lcd_x_primary_jurisdiction.merge(lcd_keys, on=['lcd_id', 'lcd_version'], how='inner')

    # ── Contractor counts (CMS primary vs multi jurisdiction) ──
    n_contractors = (
        lcd_x_contractor_f.groupby(['lcd_id', 'lcd_version']).size()
        .reset_index(name='n_contractors')
    )

    # Primary jurisdiction states (LCD-level) for single-contractor case
    primary_states = (
        lcd_x_primary_f
        .merge(state_lookup[['state_id', 'state_abbrev']], on='state_id', how='left')
        .groupby(['lcd_id', 'lcd_version'], as_index=False)
        .agg(primary_jurisdiction_states=('state_abbrev',
              lambda s: '; '.join(sorted(s.dropna().astype(str).unique()))))
    )

    # ── Contractor detail (shared) ──
    contractor_detail = (
        lcd_x_contractor_f
        .rename(columns={'last_updated': 'contractor_assigned_date'})
        .merge(
            contractor[[
                'contractor_id', 'contractor_type_id', 'contractor_version',
                'contractor_bus_name', 'contractor_number', 'dmerc_rgn',
                'address1', 'address2', 'address3', 'city', 'state_id', 'zipcode',
                'phone', 'fax', 'email', 'url', 'cmd_name', 'cmd_title',
                'status', 'status_flag', 'ignore', 'last_updated']]
            .rename(columns={'last_updated': 'contractor_info_updated',
                             'state_id': 'contractor_hq_state_id'}),
            on=['contractor_id', 'contractor_type_id', 'contractor_version'], how='left')
        .merge(contractor_type_lookup.rename(columns={'description': 'contractor_type'}),
               on='contractor_type_id', how='left')
        .merge(
            state_lookup[['state_id', 'state_abbrev', 'description']]
            .rename(columns={'state_id': 'contractor_hq_state_id',
                             'state_abbrev': 'hq_state', 'description': 'hq_state_name'}),
            on='contractor_hq_state_id', how='left')
        .merge(
            dmerc_region_lookup[['region_id', 'super_mac_description']]
            .rename(columns={'region_id': 'dmerc_rgn', 'super_mac_description': 'dmerc_region'}),
            on='dmerc_rgn', how='left')
    )

    contractor_detail = contractor_detail[
        (contractor_detail['status'] == 'A') &
        (contractor_detail['status_flag'] == 'Y') &
        ((contractor_detail['ignore'] != 'Y') | contractor_detail['ignore'].isna())
    ]

    for c in ['contractor_assigned_date', 'contractor_info_updated']:
        contractor_detail[c] = pd.to_datetime(contractor_detail[c], errors='coerce').dt.date

    contractor_with_oversight = (
        contractor_detail
        .merge(contractor_oversight[['contractor_id', 'contractor_type_id', 'contractor_version', 'region_id']],
               on=['contractor_id', 'contractor_type_id', 'contractor_version'], how='left')
        .merge(region_lookup.rename(columns={'description': 'oversight_region'}),
               on='region_id', how='left')
        .merge(n_contractors, on=['lcd_id', 'lcd_version'], how='left')
    )

    cj_with_state = (
        contractor_jurisdiction[
            ['contractor_id', 'contractor_type_id', 'contractor_version',
             'state_id', 'active_date', 'term_date', 'last_updated']]
        .rename(columns={'last_updated': 'state_linked_date',
                         'active_date': 'state_active_from',
                         'term_date': 'state_active_to'})
        .merge(state_lookup[['state_id', 'state_abbrev']], on='state_id', how='left')
    )

    for c in ['contractor_assigned_date', 'contractor_info_updated']:
        contractor_with_oversight[c] = pd.to_datetime(contractor_with_oversight[c], errors='coerce').dt.date

    group_keys = ['lcd_id', 'lcd_version', 'contractor_bus_name', 'contractor_number',
                  'contractor_type', 'cmd_name', 'cmd_title',
                  'address1', 'address2', 'address3', 'city', 'hq_state', 'zipcode',
                  'phone', 'fax', 'email', 'url', 'dmerc_region', 'oversight_region',
                  'contractor_assigned_date', 'contractor_info_updated']
    valid_keys = [k for k in group_keys if k in contractor_with_oversight.columns]


    def build_state_line(row):
        st = clean_val(row['state_abbrev'])
        fr = clean_val(row['state_active_from'])
        to = clean_val(row['state_active_to'])
        lk = clean_val(row['state_linked_date'])
        to_str = 'Ongoing' if to == 'Not Available' else to
        return f"{st} (active from: {fr} to {to_str}, linked: {lk})"


    def expand_contractor_jurisdiction(base_df):
        """Merge contractor_jurisdiction rows and aggregate jurisdiction_states per group_keys."""
        out = (
            base_df.drop_duplicates()
            .merge(cj_with_state,
                   on=['contractor_id', 'contractor_type_id', 'contractor_version'], how='left')
        )
        for c in ['state_linked_date', 'state_active_from', 'state_active_to']:
            if c in out.columns:
                out[c] = pd.to_datetime(out[c], errors='coerce').dt.date
        out['state_detail'] = out.apply(build_state_line, axis=1)
        agg = (
            out.groupby([k for k in valid_keys if k in out.columns], dropna=False)
            .agg(jurisdiction_states=('state_detail', lambda s: '; '.join(s.dropna().unique())))
            .reset_index()
        )
        return agg


    # Multi-contractor: always use CONTRACTOR_JURISDICTION
    multi_base = contractor_with_oversight[contractor_with_oversight['n_contractors'] > 1].copy()
    multi_agg = expand_contractor_jurisdiction(multi_base) if len(multi_base) else pd.DataFrame(
        columns=valid_keys + ['jurisdiction_states'])

    # Single-contractor: prefer LCD_X_PRIMARY_JURISDICTION; else CONTRACTOR_JURISDICTION
    single_base = contractor_with_oversight[contractor_with_oversight['n_contractors'] == 1].copy()
    single_parts = []
    if len(single_base):
        single_base = single_base.merge(primary_states, on=['lcd_id', 'lcd_version'], how='left')
        has_primary = (
            single_base['primary_jurisdiction_states'].notna()
            & (single_base['primary_jurisdiction_states'].astype(str).str.strip() != '')
        )
        # Rows with CMS primary jurisdiction
        sp = single_base[has_primary].drop_duplicates(subset=[k for k in valid_keys if k in single_base.columns])
        if len(sp):
            sp = sp.assign(jurisdiction_states=sp['primary_jurisdiction_states'])
            single_parts.append(sp[[c for c in valid_keys if c in sp.columns] + ['jurisdiction_states']])
        # Rows without primary -> fallback to contractor jurisdiction expansion
        fb = single_base[~has_primary]
        if len(fb):
            single_parts.append(expand_contractor_jurisdiction(fb))

    if single_parts:
        single_agg = pd.concat(single_parts, ignore_index=True)
    else:
        single_agg = pd.DataFrame(columns=valid_keys + ['jurisdiction_states'])

    contractor_states_agg = pd.concat([multi_agg, single_agg], ignore_index=True)
    # Dedupe if any overlap (should not happen)
    contractor_states_agg = contractor_states_agg.drop_duplicates(
        subset=[k for k in valid_keys if k in contractor_states_agg.columns])


    def build_address(row):
        parts = [str(row.get(k, '')) for k in ['address1', 'address2', 'address3']]
        parts = [p for p in parts if p and p not in ('nan', 'Not Available')]
        return ', '.join(parts + [f"{row.get('city', '')}, {row.get('hq_state', '')} {row.get('zipcode', '')}"])


    def build_contractor_text(row):
        addr = build_address(row)
        phone = clean_val(row.get('phone', ''))
        fax = clean_val(row.get('fax', ''))
        email = clean_val(row.get('email', ''))
        url = clean_val(row.get('url', ''))
        dmerc = clean_val(row.get('dmerc_region', ''))
        assigned = clean_val(row.get('contractor_assigned_date', ''))
        updated = clean_val(row.get('contractor_info_updated', ''))
        jur = row.get('jurisdiction_states', 'Not Available')
        if pd.isna(jur) or str(jur).strip() == '':
            jur = 'Not Available'
        return (
            f"Contractor Business Name: {row['contractor_bus_name']}\n"
            f"Contractor Type (CMS role): {row['contractor_type']}\n"
            f"CMS Contractor Number (PTAN): {row['contractor_number']}\n"
            f"Contract Medical Director: {row['cmd_name']}, {row['cmd_title']}\n"
            f"Address: {addr}\n"
            f"Phone: {phone} | Fax: {fax} | Email: {email}\n"
            f"URL: {url}\n"
            f"DME Jurisdiction: {dmerc}\n"
            f"Jurisdiction States: {jur}\n"
            f"Contractor Assigned to LCD on: {assigned} | Contractor Info Updated on: {updated}"
        )


    if contractor_states_agg.empty:
        jurisdiction_table = lcd_keys.assign(contractor_details='Not Available')
    else:
        contractor_states_agg['contractor_text'] = contractor_states_agg.apply(build_contractor_text, axis=1)
        jurisdiction_table = (
            contractor_states_agg
            .groupby(['lcd_id', 'lcd_version'], as_index=False)
            .agg(contractor_details=('contractor_text', lambda x: '\n---\n'.join(x)))
        )

    print(f'jurisdiction_table: {len(jurisdiction_table)} rows')

    # ── HCPCS codes ──
    lcd_x_hcpc_code_f['hcpc_code_detail'] = (
        'HCPC Code: ' + lcd_x_hcpc_code_f['hcpc_code_id'].astype(str) + '\n'
        + 'Short Description: ' + lcd_x_hcpc_code_f['short_description'].fillna('Not Available').astype(str) + '\n'
        + 'Long Description: ' + lcd_x_hcpc_code_f['long_description'].fillna('Not Available').astype(str) + '\n'
        + 'Last Updated: ' + pd.to_datetime(lcd_x_hcpc_code_f['last_updated'], errors='coerce').dt.date.astype(str)
    )
    hcpc_table = (
        lcd_x_hcpc_code_f
        .sort_values('hcpc_code_version', ascending=False)
        .drop_duplicates(subset=['lcd_id', 'lcd_version', 'hcpc_code_id'], keep='first')
        .groupby(['lcd_id', 'lcd_version'], as_index=False)
        .agg(hcpc_codes_detail=('hcpc_code_detail', lambda x: '\n---\n'.join(x.dropna().astype(str))))
    )
    print(f'hcpc_table: {len(hcpc_table)} LCDs')

    ncd_bridge_tbl = _lcd_related_ncd_table(lcd_keys, base)
    docs_bridge_tbl = _lcd_peer_article_crosswalk(lcd_keys, base)

    # ── LCD narrative summary (same as testing_medgemma.ipynb) ──
    def build_lcd_summary(row):
        def g(k):
            return str(row.get(k, 'Not Available') or 'Not Available')

        return (
            f"LCD Title:\n{g('title')}\n*****************************\n\n"
            f"Effective From:\n{g('effective_from')}\n*****************************\n\n"
            f"Indication (Coverage Criteria):\n{g('indication')}\n*****************************\n\n"
            f"CMS Coverage Policy Reference:\n{g('cms_cov_policy')}\n*****************************\n\n"
            f"Keywords:\n{g('keywords')}"
        )


    filtered['lcd_summary'] = filtered.apply(build_lcd_summary, axis=1)

    # ── Final merge (notebook-style narrative + HCPCS/contractor + NCD/article bridges) ──
    final = filtered[['lcd_id', 'lcd_version', 'title', 'lcd_summary']].copy()
    final = final.merge(jurisdiction_table, on=['lcd_id', 'lcd_version'], how='left')
    final = final.merge(hcpc_table, on=['lcd_id', 'lcd_version'], how='left')

    link_tbl = ncd_bridge_tbl.merge(docs_bridge_tbl, on=["lcd_id", "lcd_version"], how="left")
    final = final.merge(link_tbl, on=["lcd_id", "lcd_version"], how="left")

    text_fill = ["contractor_details", "hcpc_codes_detail"]
    link_fill = [
        "related_ncd_ids",
        "related_ncd_versions",
        "related_lcd_ids",
        "related_lcd_versions",
        "related_article_ids",
        "related_article_versions",
    ]
    for col in text_fill:
        if col in final.columns:
            final[col] = final[col].fillna("Not Available")
    for col in link_fill:
        if col in final.columns:
            final[col] = final[col].fillna("").astype(str).replace("nan", "")

    final = final[[
        'lcd_id', 'lcd_version', 'title', 'lcd_summary', 'hcpc_codes_detail', 'contractor_details',
        'related_ncd_ids', 'related_ncd_versions',
        'related_lcd_ids', 'related_lcd_versions',
        'related_article_ids', 'related_article_versions',
    ]]

    dup = final.duplicated(["lcd_id", "lcd_version"]).sum()
    if dup:
        raise AssertionError(f"Duplicate (lcd_id, lcd_version) rows in final: {dup}")
    return final


def get_lcd_by_id(df: pd.DataFrame, lcd_id: int, lcd_version: int | None = None) -> pd.DataFrame:
    q = df["lcd_id"] == lcd_id
    if lcd_version is not None:
        q &= df["lcd_version"] == lcd_version
    return df.loc[q].copy()


def run(out_csv: str | Path = "lcd_final_table.csv", base_lcd: str | Path = BASE_LCD) -> pd.DataFrame:
    final = build_lcd_final(base_lcd)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nFinal shape: {final.shape}")
    print("Columns:", list(final.columns))
    print("\n=== % Not Available per enrichment col ===")
    for col in ["contractor_details", "hcpc_codes_detail"]:
        if col in final.columns:
            pct = (final[col] == "Not Available").mean() * 100
            print(f"  {col}: {pct:.1f}%")
    for col in [
        "related_ncd_ids",
        "related_ncd_versions",
        "related_lcd_ids",
        "related_lcd_versions",
        "related_article_ids",
        "related_article_versions",
    ]:
        if col in final.columns:
            pct = (final[col].astype(str).str.strip() == "").mean() * 100
            print(f"  {col}: {pct:.1f}% empty")
    print(f"\nSaved: {out_csv}")
    s = final.iloc[0]
    print(f"\n=== Sample (lcd_id={s.lcd_id}, v{s.lcd_version}) ===")
    print("title:", repr(str(s.title))[:200])
    print("\n--- lcd_summary (first 600 chars) ---")
    print(str(s.lcd_summary)[:600])
    return final


if __name__ == "__main__":
    run()
                                                                                                                                                                                                                                                                                                                                                                                                                                           