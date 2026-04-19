"""
Article preprocessing — CMS MCD Article export (incl. billing/coding / LCA-style rows).

Output: article_final_table.csv — one row per (article_id, article_version), with six join columns
(semicolon-aligned ids/versions; empty if none): related_ncd_*, related_lcd_*, related_article_*,
plus contractor/code rollups. Non-zero r_ncd_id only for NCD links.
  (ncd_final_table.csv has four link columns only—inbound LCD/article to that NCD; article rows keep related_ncd_* for cited NCDs.)
  All filtered CMS versions kept, not “latest only” per article_id.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_ARTICLE = r'current_article\current_article_files'
ENC = 'latin1'
LINK_SEP = ';'


def _sorted_unique_pairs_strs(pairs: list[tuple[int, int]]) -> tuple[str, str]:
    if not pairs:
        return '', ''
    norm: list[tuple[int, int]] = []
    for a, b in pairs:
        try:
            norm.append((int(a), int(b)))
        except (TypeError, ValueError):
            continue
    if not norm:
        return '', ''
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


def build_article_final(base_article: str | Path = BASE_ARTICLE) -> pd.DataFrame:
    base = Path(base_article)
    # ── Load ──
    article = pd.read_csv(base / 'article.csv', encoding=ENC)
    article_future_retire = pd.read_csv(base / 'article_future_retire.csv', encoding=ENC)
    article_type_lookup = pd.read_csv(base / 'article_type_lookup.csv', encoding=ENC)
    article_x_contractor = pd.read_csv(base / 'article_x_contractor.csv', encoding=ENC)
    article_x_hcpc_code = pd.read_csv(base / 'article_x_hcpc_code.csv', encoding=ENC)
    article_x_hcpc_modifier = pd.read_csv(base / 'article_x_hcpc_modifier.csv', encoding=ENC)
    article_x_bill_code = pd.read_csv(base / 'article_x_bill_code.csv', encoding=ENC)
    article_x_revenue_code = pd.read_csv(base / 'article_x_revenue_code.csv', encoding=ENC)
    article_x_icd10_covered = pd.read_csv(base / 'article_x_icd10_covered.csv', encoding=ENC)
    article_x_icd10_noncovered = pd.read_csv(base / 'article_x_icd10_noncovered.csv', encoding=ENC)
    article_related_documents = pd.read_csv(base / 'article_related_documents.csv', encoding=ENC)
    article_related_ncd_documents = pd.read_csv(base / 'article_related_ncd_documents.csv', encoding=ENC)
    contractor = pd.read_csv(base / 'contractor.csv', encoding=ENC)
    contractor_jurisdiction = pd.read_csv(base / 'contractor_jurisdiction.csv', encoding=ENC)
    contractor_oversight = pd.read_csv(base / 'contractor_oversight.csv', encoding=ENC)
    contractor_type_lookup = pd.read_csv(base / 'contractor_type_lookup.csv', encoding=ENC)
    state_lookup = pd.read_csv(base / 'state_lookup.csv', encoding=ENC)
    region_lookup = pd.read_csv(base / 'region_lookup.csv', encoding=ENC)
    dmerc_region_lookup = pd.read_csv(base / 'dmerc_region_lookup.csv', encoding=ENC)
    print('All CSVs loaded.')

    date_cols = ['article_pub_date', 'article_eff_date', 'article_end_date',
                 'last_updated', 'article_rev_end_date', 'date_retired']
    for c in date_cols:
        if c in article.columns:
            article[c] = pd.to_datetime(article[c], errors='coerce').dt.date
    
    str_cols = [c for c in article.select_dtypes(include=['object', 'string']).columns
                if c not in date_cols]
    for col in str_cols:
        article[col] = article[col].apply(strip_html)
    print('Cleaned text columns.')
    
    # ── Filter ──
    filtered = article[article['display_id'].isna()].copy()
    print(f'Final versions only:  {len(filtered)}')
    filtered = filtered[filtered['status'] == 'A']
    print(f'Active:               {len(filtered)}')
    filtered = filtered[filtered['date_retired'].isna()]
    print(f'Not retired:          {len(filtered)}')
    future_ids = article_future_retire[
        pd.to_datetime(article_future_retire['retire_dt'], errors='coerce') <= datetime.now()
    ]['article_id'].unique()
    filtered = filtered[~filtered['article_id'].isin(future_ids)]
    print(f'Excl. future-retired: {len(filtered)}')
    filtered = filtered[filtered['icd10_doc'] == 'Y']
    print(f'ICD-10 only:          {len(filtered)}')
    
    null_cols = [c for c in filtered.columns if filtered[c].isna().mean() == 1.0]
    filtered.drop(columns=null_cols, inplace=True)
    single_val = [c for c in filtered.columns if filtered[c].nunique() <= 1]
    filtered.drop(columns=single_val, inplace=True)
    
    filtered['effective_from'] = filtered['article_eff_date'].where(
        filtered['article_eff_date'].notna(), filtered['last_updated'])
    
    filtered = filtered.merge(
        article_type_lookup[['article_type_id', 'description']].rename(
            columns={'article_type_id': 'article_type', 'description': 'article_type_name'}),
        on='article_type', how='left')
    filtered['article_type_name'] = filtered['article_type_name'].fillna('Not Available')
    print('Article type distribution:')
    print(filtered['article_type_name'].value_counts().to_string())

    article_keys = filtered[['article_id', 'article_version']].drop_duplicates()

    # ── Contractor detail (mirrors LCD pipeline) ──
    def clean_val(v):
        s = str(v)
        if s in ('nan', 'NaT', 'None', '', 'Not Available'):
            return 'Not Available'
        if '.' in s and s.replace('.', '').replace('-', '').isdigit():
            try:
                return str(int(float(s)))
            except (ValueError, OverflowError):
                pass
        return s
    
    contractor_detail = (
        article_x_contractor.merge(article_keys, on=['article_id', 'article_version'], how='inner')
        .rename(columns={'last_updated': 'contractor_assigned_date'})
        .merge(
            contractor[['contractor_id', 'contractor_type_id', 'contractor_version',
                         'contractor_bus_name', 'contractor_number', 'dmerc_rgn',
                         'address1', 'address2', 'address3', 'city', 'state_id', 'zipcode',
                         'phone', 'fax', 'email', 'url', 'cmd_name', 'cmd_title',
                         'status', 'status_flag', 'ignore', 'last_updated']]
            .rename(columns={'last_updated': 'contractor_info_updated',
                             'state_id': 'contractor_hq_state_id'}),
            on=['contractor_id', 'contractor_type_id', 'contractor_version'], how='left'
        )
        .merge(contractor_type_lookup.rename(columns={'description': 'contractor_type'}),
               on='contractor_type_id', how='left')
        .merge(
            state_lookup[['state_id', 'state_abbrev', 'description']]
            .rename(columns={'state_id': 'contractor_hq_state_id',
                             'state_abbrev': 'hq_state', 'description': 'hq_state_name'}),
            on='contractor_hq_state_id', how='left'
        )
        .merge(
            dmerc_region_lookup[['region_id', 'super_mac_description']]
            .rename(columns={'region_id': 'dmerc_rgn', 'super_mac_description': 'dmerc_region'}),
            on='dmerc_rgn', how='left'
        )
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
        .merge(region_lookup.rename(columns={'description': 'oversight_region'}), on='region_id', how='left')
    )
    
    contractor_with_states = (
        contractor_with_oversight.drop_duplicates()
        .merge(
            contractor_jurisdiction[['contractor_id', 'contractor_type_id', 'contractor_version',
                                      'state_id', 'active_date', 'term_date', 'last_updated']]
            .rename(columns={'last_updated': 'state_linked_date',
                             'active_date': 'state_active_from',
                             'term_date': 'state_active_to'})
            .merge(state_lookup[['state_id', 'state_abbrev']], on='state_id', how='left'),
            on=['contractor_id', 'contractor_type_id', 'contractor_version'], how='left'
        )
    )
    
    for c in ['contractor_assigned_date', 'contractor_info_updated',
              'state_linked_date', 'state_active_from', 'state_active_to']:
        contractor_with_states[c] = pd.to_datetime(contractor_with_states[c], errors='coerce').dt.date
    
    def build_state_line(row):
        st = clean_val(row['state_abbrev'])
        fr = clean_val(row['state_active_from'])
        to = clean_val(row['state_active_to'])
        lk = clean_val(row['state_linked_date'])
        to_str = 'Ongoing' if to == 'Not Available' else to
        return f"{st} (active from: {fr} to {to_str}, linked: {lk})"
    
    contractor_with_states['state_detail'] = contractor_with_states.apply(build_state_line, axis=1)
    
    group_keys = ['article_id', 'article_version', 'contractor_bus_name', 'contractor_number',
                  'contractor_type', 'cmd_name', 'cmd_title',
                  'address1', 'address2', 'address3', 'city', 'hq_state', 'zipcode',
                  'phone', 'fax', 'email', 'url', 'dmerc_region', 'oversight_region',
                  'contractor_assigned_date', 'contractor_info_updated']
    valid_keys = [k for k in group_keys if k in contractor_with_states.columns]
    
    contractor_states_agg = (
        contractor_with_states
        .groupby(valid_keys, dropna=False)
        .agg(jurisdiction_states=('state_detail', lambda s: '; '.join(s.dropna().unique())))
        .reset_index()
    )
    
    def build_address(row):
        parts = [str(row.get(k, '')) for k in ['address1', 'address2', 'address3']]
        parts = [p for p in parts if p and p not in ('nan', 'Not Available')]
        return ', '.join(parts + [f"{row.get('city', '')}, {row.get('hq_state', '')} {row.get('zipcode', '')}"])
    
    def build_contractor_text(row):
        return (
            f"Contractor Business Name: {row['contractor_bus_name']}\n"
            f"Contractor Type (CMS role): {row['contractor_type']}\n"
            f"CMS Contractor Number (PTAN): {row['contractor_number']}\n"
            f"Contract Medical Director: {row['cmd_name']}, {row['cmd_title']}\n"
            f"Address: {build_address(row)}\n"
            f"Phone: {clean_val(row.get('phone', ''))} | Fax: {clean_val(row.get('fax', ''))} | Email: {clean_val(row.get('email', ''))}\n"
            f"URL: {clean_val(row.get('url', ''))}\n"
            f"DME Jurisdiction: {clean_val(row.get('dmerc_region', ''))}\n"
            f"Jurisdiction States: {row['jurisdiction_states']}\n"
            f"Contractor Assigned on: {clean_val(row.get('contractor_assigned_date', ''))} | Updated: {clean_val(row.get('contractor_info_updated', ''))}"
        )
    
    contractor_states_agg['contractor_text'] = contractor_states_agg.apply(build_contractor_text, axis=1)
    
    jurisdiction_table = (
        contractor_states_agg
        .groupby(['article_id', 'article_version'])
        .agg(contractor_details=('contractor_text', lambda x: '\n---\n'.join(x)))
        .reset_index()
    )
    print(f'jurisdiction_table: {len(jurisdiction_table)} rows')
    
    # ── HCPC codes ──
    article_x_hcpc_code = article_x_hcpc_code.merge(article_keys, on=['article_id', 'article_version'], how='inner')
    article_x_hcpc_code['hcpc_code_detail'] = (
        'HCPC Code: ' + article_x_hcpc_code['hcpc_code_id'].astype(str) + '\n'
        + 'Short Description: ' + article_x_hcpc_code['short_description'].fillna('Not Available').astype(str) + '\n'
        + 'Long Description: ' + article_x_hcpc_code['long_description'].fillna('Not Available').astype(str) + '\n'
        + 'Last Updated: ' + pd.to_datetime(article_x_hcpc_code['last_updated'], errors='coerce').dt.date.astype(str)
    )
    hcpc_table = (
        article_x_hcpc_code
        .sort_values('hcpc_code_version', ascending=False)
        .drop_duplicates(subset=['article_id', 'article_version', 'hcpc_code_id'], keep='first')
        .groupby(['article_id', 'article_version'])
        .agg(hcpc_codes_detail=('hcpc_code_detail', lambda x: '\n---\n'.join(x.dropna().astype(str))))
        .reset_index()
    )
    print(f'hcpc_table: {len(hcpc_table)} articles')
    
    # ── HCPC modifiers ──
    article_x_hcpc_modifier = article_x_hcpc_modifier.merge(article_keys, on=['article_id', 'article_version'], how='inner')
    article_x_hcpc_modifier['modifier_detail'] = (
        'Modifier Code: ' + article_x_hcpc_modifier['hcpc_modifier_code_id'].astype(str) + '\n'
        + 'Description: ' + article_x_hcpc_modifier['description'].fillna('Not Available').astype(str)
    )
    modifier_table = (
        article_x_hcpc_modifier
        .sort_values('hcpc_modifier_code_version', ascending=False)
        .drop_duplicates(subset=['article_id', 'article_version', 'hcpc_modifier_code_id'], keep='first')
        .groupby(['article_id', 'article_version'])
        .agg(hcpc_modifier_detail=('modifier_detail', lambda x: '\n---\n'.join(x)))
        .reset_index()
    )
    print(f'modifier_table: {len(modifier_table)} articles')
    
    # ── Bill codes ──
    article_x_bill_code = article_x_bill_code.merge(article_keys, on=['article_id', 'article_version'], how='inner')
    article_x_bill_code['bill_code_detail'] = (
        'Bill Code: ' + article_x_bill_code['bill_code_id'].astype(str) + '\n'
        + 'Description: ' + article_x_bill_code['description'].fillna('Not Available').astype(str)
    )
    bill_table = (
        article_x_bill_code
        .sort_values('bill_code_version', ascending=False)
        .drop_duplicates(subset=['article_id', 'article_version', 'bill_code_id'], keep='first')
        .groupby(['article_id', 'article_version'])
        .agg(bill_codes_detail=('bill_code_detail', lambda x: '\n---\n'.join(x)))
        .reset_index()
    )
    print(f'bill_table: {len(bill_table)} articles')
    
    # ── Revenue codes ──
    article_x_revenue_code = article_x_revenue_code.merge(article_keys, on=['article_id', 'article_version'], how='inner')
    article_x_revenue_code['revenue_code_detail'] = (
        'Revenue Code: ' + article_x_revenue_code['revenue_code_id'].astype(str) + '\n'
        + 'Description: ' + article_x_revenue_code['description'].fillna('Not Available').astype(str)
    )
    revenue_table = (
        article_x_revenue_code
        .sort_values('revenue_code_version', ascending=False)
        .drop_duplicates(subset=['article_id', 'article_version', 'revenue_code_id'], keep='first')
        .groupby(['article_id', 'article_version'])
        .agg(revenue_codes_detail=('revenue_code_detail', lambda x: '\n---\n'.join(x)))
        .reset_index()
    )
    print(f'revenue_table: {len(revenue_table)} articles')
    
    # ── ICD-10 covered ──
    icd10_cov = (
        article_x_icd10_covered.merge(article_keys, on=['article_id', 'article_version'], how='inner')
        .sort_values('icd10_code_version', ascending=False)
        .drop_duplicates(subset=['article_id', 'article_version', 'icd10_code_id'], keep='first')
        .assign(detail=lambda d: d['icd10_code_id'].astype(str) + ' - ' + d['description'].fillna('Not Available').astype(str))
        .sort_values(['article_id', 'article_version', 'sort_order'])
        .groupby(['article_id', 'article_version'])
        .agg(icd10_covered_codes=('detail', lambda x: '; '.join(x)))
        .reset_index()
    )
    print(f'icd10_covered_table: {len(icd10_cov)} articles')
    
    # ── ICD-10 noncovered ──
    icd10_noncov = (
        article_x_icd10_noncovered.merge(article_keys, on=['article_id', 'article_version'], how='inner')
        .sort_values('icd10_code_version', ascending=False)
        .drop_duplicates(subset=['article_id', 'article_version', 'icd10_code_id'], keep='first')
        .assign(detail=lambda d: d['icd10_code_id'].astype(str) + ' - ' + d['description'].fillna('Not Available').astype(str))
        .sort_values(['article_id', 'article_version', 'sort_order'])
        .groupby(['article_id', 'article_version'])
        .agg(icd10_noncovered_codes=('detail', lambda x: '; '.join(x)))
        .reset_index()
    )
    print(f'icd10_noncovered_table: {len(icd10_noncov)} articles')
    
    # ── Related documents / NCD (parallel id;version columns for joins) ──
    ard = article_related_documents.merge(article_keys, on=['article_id', 'article_version'], how='inner')
    anc = article_related_ncd_documents.merge(article_keys, on=['article_id', 'article_version'], how='inner')
    anc['_r_ncd'] = pd.to_numeric(anc['r_ncd_id'], errors='coerce').fillna(0).astype(int)
    anc = anc[anc['_r_ncd'] != 0].copy()

    if anc.empty:
        ncd_links = article_keys.assign(related_ncd_ids='', related_ncd_versions='')
    else:

        def _ncd_agg(sub: pd.DataFrame) -> pd.Series:
            pairs = list(
                zip(
                    sub['_r_ncd'].astype(int),
                    pd.to_numeric(sub['r_ncd_version'], errors='coerce').fillna(0).astype(int),
                ),
            )
            ids, vers = _sorted_unique_pairs_strs(pairs)
            return pd.Series({'related_ncd_ids': ids, 'related_ncd_versions': vers})

        core_ncd = (
            anc.groupby(['article_id', 'article_version'], group_keys=False)
            .apply(_ncd_agg)
            .reset_index()
        )
        ncd_links = article_keys.merge(core_ncd, on=['article_id', 'article_version'], how='left').fillna(
            {'related_ncd_ids': '', 'related_ncd_versions': ''},
        )

    doc_rows = []
    if not ard.empty:
        for (art_id, art_ver), sub in ard.groupby(['article_id', 'article_version']):
            lcd_pairs: list[tuple[int, int]] = []
            art_pairs: list[tuple[int, int]] = []
            for _, r in sub.iterrows():
                lid = r.get('r_lcd_id')
                if pd.notna(lid) and str(lid).strip() not in ('', 'nan', 'None'):
                    try:
                        li = int(float(lid))
                        lv = r.get('r_lcd_version')
                        v = int(float(lv)) if pd.notna(lv) and str(lv).strip() not in ('', 'nan', 'None') else 0
                        lcd_pairs.append((li, v))
                    except (ValueError, TypeError):
                        pass
                rid = r.get('r_article_id')
                if pd.notna(rid) and str(rid).strip() not in ('', 'nan', 'None'):
                    try:
                        ri = int(float(rid))
                        rv = r.get('r_article_version')
                        v = int(float(rv)) if pd.notna(rv) and str(rv).strip() not in ('', 'nan', 'None') else 0
                        art_pairs.append((ri, v))
                    except (ValueError, TypeError):
                        pass
            li, lv = _sorted_unique_pairs_strs(lcd_pairs)
            ai, avs = _sorted_unique_pairs_strs(art_pairs)
            doc_rows.append(
                {
                    'article_id': art_id,
                    'article_version': art_ver,
                    'related_lcd_ids': li,
                    'related_lcd_versions': lv,
                    'related_article_ids': ai,
                    'related_article_versions': avs,
                },
            )
    doc_core = pd.DataFrame(doc_rows) if doc_rows else None
    if doc_core is None or doc_core.empty:
        doc_links = article_keys.assign(
            related_lcd_ids='',
            related_lcd_versions='',
            related_article_ids='',
            related_article_versions='',
        )
    else:
        doc_links = article_keys.merge(doc_core, on=['article_id', 'article_version'], how='left').fillna(
            {
                'related_lcd_ids': '',
                'related_lcd_versions': '',
                'related_article_ids': '',
                'related_article_versions': '',
            },
        )

    link_tbl = ncd_links.merge(doc_links, on=['article_id', 'article_version'], how='left')
    for c in [
        'related_ncd_ids',
        'related_ncd_versions',
        'related_lcd_ids',
        'related_lcd_versions',
        'related_article_ids',
        'related_article_versions',
    ]:
        if c in link_tbl.columns:
            link_tbl[c] = link_tbl[c].fillna('').astype(str).replace('nan', '')
    print(f'link_tbl rows: {len(link_tbl)}')
    
    # ── Article summary ──
    def build_article_summary(row):
        def g(k): return str(row.get(k, 'Not Available') or 'Not Available')
        return (
            f"Article Title:\n{g('title')}\n*****************************\n\n"
            f"Article Type:\n{g('article_type_name')}\n*****************************\n\n"
            f"Effective From:\n{g('effective_from')}\n*****************************\n\n"
            f"Description (Coverage/Coding Guidance):\n{g('description')}\n*****************************\n\n"
            f"CMS Coverage Policy Reference:\n{g('cms_cov_policy')}\n*****************************\n\n"
            f"Revenue Code Paragraph:\n{g('revenue_para')}\n*****************************\n\n"
            f"Additional ICD-10 Information:\n{g('add_icd10_info')}\n*****************************\n\n"
            f"Keywords:\n{g('keywords')}"
        )
    
    filtered['article_summary'] = filtered.apply(build_article_summary, axis=1)
    
    # ── Final merge ──
    final = filtered[['article_id', 'article_version', 'title', 'article_type_name',
                       'effective_from', 'article_summary']].copy()
    
    for tbl in [jurisdiction_table, hcpc_table, modifier_table, bill_table, revenue_table,
                icd10_cov, icd10_noncov, link_tbl]:
        final = final.merge(tbl, on=['article_id', 'article_version'], how='left')
    
    fill_cols = ['contractor_details', 'hcpc_codes_detail', 'hcpc_modifier_detail',
                 'bill_codes_detail', 'revenue_codes_detail',
                 'icd10_covered_codes', 'icd10_noncovered_codes',
                 'related_ncd_ids', 'related_ncd_versions',
                 'related_lcd_ids', 'related_lcd_versions',
                 'related_article_ids', 'related_article_versions']
    for col in fill_cols:
        if col in final.columns:
            if col.startswith('related_'):
                final[col] = final[col].fillna('').astype(str).replace('nan', '')
            else:
                final[col] = final[col].fillna('Not Available')

    assert final.duplicated(['article_id', 'article_version']).sum() == 0
    return final


def get_article_by_id(df: pd.DataFrame, article_id: int, article_version: int | None = None) -> pd.DataFrame:
    q = df["article_id"] == article_id
    if article_version is not None:
        q &= df["article_version"] == article_version
    return df.loc[q].copy()


def run(out_csv: str | Path = "article_final_table.csv", base_article: str | Path = BASE_ARTICLE) -> pd.DataFrame:
    final = build_article_final(base_article)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nFinal shape: {final.shape}")
    print(f"Columns: {list(final.columns)}")
    print("\n=== Coverage (% Not Available per enrichment col) ===")
    fill_cols = [
        "contractor_details", "hcpc_codes_detail", "hcpc_modifier_detail",
        "bill_codes_detail", "revenue_codes_detail",
        "icd10_covered_codes", "icd10_noncovered_codes",
    ]
    link_cols = [
        "related_ncd_ids", "related_ncd_versions",
        "related_lcd_ids", "related_lcd_versions",
        "related_article_ids", "related_article_versions",
    ]
    for col in fill_cols:
        if col in final.columns:
            pct = (final[col] == "Not Available").mean() * 100
            print(f"  {col}: {pct:.1f}% Not Available")
    for col in link_cols:
        if col in final.columns:
            pct = (final[col].astype(str).str.strip() == "").mean() * 100
            print(f"  {col}: {pct:.1f}% empty")
    print(f"\nSaved: {out_csv}")
    s = final.iloc[0]
    print(f"\n=== Sample row (article_id={s.article_id}, v{s.article_version}) ===")
    print("title:", repr(str(s.title))[:200])
    return final


if __name__ == "__main__":
    run()
                                                                                                                                                                                                                                                                                                                                                                                               