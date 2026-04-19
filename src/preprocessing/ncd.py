"""
NCD preprocessing (CMS MCD NCD export), aligned with the NCD Data Dictionary:

  Core tables (under current_ncd/ncd_csv):
    - ncd_trkg: NCD_id, NCD_vrsn_num, natl_cvrg_type, cvrg_lvl_cd, manual section/title,
      dates (NCD_efctv_dt, NCD_impltn_dt, NCD_trmntn_dt), narrative fields, pblctn_cd, flags, etc.
    - ncd_trkg_bnft_xref + ncd_bnft_ctgry_ref: benefit categories per (NCD_id, NCD_vrsn_num)
    - ncd_pblctn_ref: publication title/number by pblctn_cd

  LCD / Article linkage is NOT in the NCD zip; CMS publishes it on the LCD and Article sides:
    - current_lcd/current_lcd_csv/lcd_related_ncd_documents.csv  (lcd_id, lcd_version -> r_ncd_id, r_ncd_version)
    - current_article/.../article_related_ncd_documents.csv       (article_id, article_version -> r_ncd_id, r_ncd_version)
  r_ncd_id == 0 means no related NCD per dictionary.

  LCA-style “billing/coding” articles are still Article rows; they tie to LCD via
  article_related_documents / lcd_related_documents (see run_article_preprocessing / run_lcd_preprocessing),
  not via a separate LCA table in these CSVs.

  Cross-links (four columns on this file; LCD/Article also have related_ncd_* toward other docs):
    related_lcd_ids / related_lcd_versions — LCDs citing this NCD (from lcd_related_ncd_documents).
    related_article_ids / related_article_versions — Articles citing this NCD.
  Values are semicolon-separated integers; position i in ids matches i in versions.
  We keep every CMS row that passes filters (multiple versions per id), not “latest only”.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

BASE_NCD = r'current_ncd\ncd_csv'
BASE_LCD = r'current_lcd\current_lcd_csv'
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


CVRG_LVL_MAP = {
    1: 'National Coverage (Covered)',
    2: 'National Coverage Determination',
    3: 'Non-Covered / Conditional',
    4: 'Retired',
}


def strip_html(text):
    if pd.isna(text):
        return 'Not Available'
    text = re.sub(r'<br\s*/?>', '\n', str(text))
    text = re.sub(r'<[^>]+>', '', text)
    for ent, rep in [('&nbsp;', ' '), ('&amp;', '&'), ('&lt;', '<'), ('&gt;', '>'),
                     ('&rsquo;', "'"), ('&ldquo;', '"'), ('&rdquo;', '"'),
                     ('&lsquo;', "'"), ('&ndash;', '-'), ('&mdash;', '-')]:
        text = text.replace(ent, rep)
    text = re.sub(r'&#\d+;', '', text)
    text = re.sub(r'&[a-zA-Z]+;', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()
    return 'Not Available' if text.upper() == 'N/A' or text == '' else text


def load_ncd_sources(base_ncd: str | Path = BASE_NCD) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = Path(base_ncd)
    ncd = pd.read_csv(base / 'ncd_trkg.csv', encoding=ENC)
    bnft_ref = pd.read_csv(base / 'ncd_bnft_ctgry_ref.csv', encoding=ENC)
    pblctn = pd.read_csv(base / 'ncd_pblctn_ref.csv', encoding=ENC)
    bnft_xref = pd.read_csv(base / 'ncd_trkg_bnft_xref.csv', encoding=ENC)
    return ncd, bnft_ref, pblctn, bnft_xref


def parse_ncd_dates(ncd: pd.DataFrame) -> None:
    date_cols = [
        'NCD_efctv_dt', 'NCD_impltn_dt', 'NCD_trmntn_dt',
        'trnsmtl_issnc_dt', 'creatd_tmstmp', 'last_updt_tmstmp', 'last_clrnc_tmstmp',
    ]
    for c in date_cols:
        if c in ncd.columns:
            ncd[c] = pd.to_datetime(ncd[c], errors='coerce').dt.date


def filter_active_ncd(ncd: pd.DataFrame) -> pd.DataFrame:
    """Active = not terminated and not retired coverage level (cvrg_lvl_cd != 4)."""
    out = ncd[ncd['NCD_trmntn_dt'].isna()].copy()
    out = out[out['cvrg_lvl_cd'] != 4]
    out['coverage_level'] = out['cvrg_lvl_cd'].map(CVRG_LVL_MAP).fillna('Unknown')
    return out


def attach_publication(filtered: pd.DataFrame, pblctn: pd.DataFrame) -> pd.DataFrame:
    p = pblctn[['pblctn_cd', 'pblctn_num', 'pblctn_title']].rename(
        columns={'pblctn_num': 'publication_number', 'pblctn_title': 'publication_title'},
    )
    out = filtered.merge(p, on='pblctn_cd', how='left')
    out['publication_number'] = out['publication_number'].fillna('Not Available')
    out['publication_title'] = out['publication_title'].fillna('Not Available')
    return out


def build_benefit_categories(bnft_xref: pd.DataFrame, bnft_ref: pd.DataFrame) -> pd.DataFrame:
    bnft_with_desc = bnft_xref.merge(bnft_ref, on='bnft_ctgry_cd', how='left')
    return (
        bnft_with_desc.groupby(['NCD_id', 'NCD_vrsn_num'], as_index=False)
        .agg(benefit_categories=('bnft_ctgry_desc', lambda x: '; '.join(x.dropna().astype(str))))
    )


def _ncd_crosswalk_from_lcd(lcd_path: Path) -> pd.DataFrame:
    if not lcd_path.is_file():
        print(f'Warning: missing {lcd_path}; related_lcd_* will be empty.')
        return pd.DataFrame(
            columns=[
                'ncd_id', 'ncd_version',
                'related_lcd_ids', 'related_lcd_versions',
            ],
        )
    df = pd.read_csv(lcd_path, encoding=ENC)
    rid = pd.to_numeric(df['r_ncd_id'], errors='coerce').fillna(0).astype(int)
    df = df.loc[rid != 0].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                'ncd_id', 'ncd_version',
                'related_lcd_ids', 'related_lcd_versions',
            ],
        )
    df['ncd_id'] = rid.astype(int)
    df['ncd_version'] = pd.to_numeric(df['r_ncd_version'], errors='coerce').fillna(0).astype(int)
    df['lcd_id'] = pd.to_numeric(df['lcd_id'], errors='coerce').astype('Int64')
    df['lcd_version'] = pd.to_numeric(df['lcd_version'], errors='coerce').astype('Int64')

    def _lcd_pairs(sub: pd.DataFrame) -> pd.Series:
        pairs = list(
            zip(sub['lcd_id'].astype(int), sub['lcd_version'].astype(int)),
        )
        ids, vers = _sorted_unique_pairs_strs(pairs)
        return pd.Series({'related_lcd_ids': ids, 'related_lcd_versions': vers})

    return (
        df.groupby(['ncd_id', 'ncd_version'], group_keys=False)
        .apply(_lcd_pairs)
        .reset_index()
    )


def _ncd_crosswalk_from_articles(art_path: Path) -> pd.DataFrame:
    if not art_path.is_file():
        print(f'Warning: missing {art_path}; related_article_* will be empty.')
        return pd.DataFrame(
            columns=[
                'ncd_id', 'ncd_version',
                'related_article_ids', 'related_article_versions',
            ],
        )
    df = pd.read_csv(art_path, encoding=ENC)
    rid = pd.to_numeric(df['r_ncd_id'], errors='coerce').fillna(0).astype(int)
    df = df.loc[rid != 0].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                'ncd_id', 'ncd_version',
                'related_article_ids', 'related_article_versions',
            ],
        )
    df['ncd_id'] = rid.astype(int)
    df['ncd_version'] = pd.to_numeric(df['r_ncd_version'], errors='coerce').fillna(0).astype(int)
    df['article_id'] = pd.to_numeric(df['article_id'], errors='coerce').astype('Int64')
    df['article_version'] = pd.to_numeric(df['article_version'], errors='coerce').astype('Int64')

    def _art_pairs(sub: pd.DataFrame) -> pd.Series:
        pairs = list(
            zip(sub['article_id'].astype(int), sub['article_version'].astype(int)),
        )
        ids, vers = _sorted_unique_pairs_strs(pairs)
        return pd.Series({'related_article_ids': ids, 'related_article_versions': vers})

    return (
        df.groupby(['ncd_id', 'ncd_version'], group_keys=False)
        .apply(_art_pairs)
        .reset_index()
    )


def build_ncd_reverse_crosswalk(
    base_lcd: str | Path = BASE_LCD,
    base_article: str | Path = BASE_ARTICLE,
) -> pd.DataFrame:
    """One row per (ncd_id, ncd_version) with parallel id/version strings for LCD and Article links."""
    lcd_tbl = _ncd_crosswalk_from_lcd(Path(base_lcd) / 'lcd_related_ncd_documents.csv')
    art_tbl = _ncd_crosswalk_from_articles(Path(base_article) / 'article_related_ncd_documents.csv')
    if lcd_tbl.empty and art_tbl.empty:
        return pd.DataFrame(
            columns=[
                'ncd_id', 'ncd_version',
                'related_lcd_ids', 'related_lcd_versions',
                'related_article_ids', 'related_article_versions',
            ],
        )
    out = lcd_tbl.merge(art_tbl, on=['ncd_id', 'ncd_version'], how='outer')
    for col in (
        'related_lcd_ids',
        'related_lcd_versions',
        'related_article_ids',
        'related_article_versions',
    ):
        if col not in out.columns:
            out[col] = ''
        else:
            out[col] = out[col].fillna('')
    return out


def strip_ncd_text_columns(ncd: pd.DataFrame) -> None:
    text_cols = ['indctn_lmtn', 'itm_srvc_desc', 'xref_txt', 'othr_txt', 'rev_hstry', 'ncd_keyword']
    for col in text_cols:
        if col in ncd.columns:
            ncd[col] = ncd[col].apply(strip_html)


def build_ncd_summary(row) -> str:
    def g(k):
        v = row.get(k, 'Not Available')
        return 'Not Available' if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)

    title = g('NCD_mnl_sect_title')
    sect = g('NCD_mnl_sect')
    pub_num = g('publication_number')
    pub_title = g('publication_title')
    eff_dt = g('NCD_efctv_dt')
    impltn_dt = g('NCD_impltn_dt')
    cov_level = g('coverage_level')
    natl = g('national_coverage')
    itm_desc = g('itm_srvc_desc')
    indctn = g('indctn_lmtn')
    xref = g('xref_txt')
    othr = g('othr_txt')
    keywords = g('ncd_keyword')
    rev = g('rev_hstry')
    benefit_cats = g('benefit_categories')
    transmittal = g('trnsmtl_num')
    trnsmtl_url = g('trnsmtl_url')
    trnsmtl_dt = g('trnsmtl_issnc_dt')
    lab_ncd = 'Yes' if str(row.get('NCD_lab', 'False')) == 'True' else 'No'
    under_rvw = 'Yes' if str(row.get('under_rvw', 'False')) == 'True' else 'No'
    chg_rqst = g('chg_rqst_num')
    rlcd_ids = g('related_lcd_ids')
    rlcd_ver = g('related_lcd_versions')
    rart_ids = g('related_article_ids')
    rart_ver = g('related_article_versions')

    return (
        f"NCD Title:\n{title}\n*****************************\n\n"
        f"Manual Section:\n{sect}\n*****************************\n\n"
        f"Coverage Level:\n{cov_level}\n*****************************\n\n"
        f"National coverage (natl_cvrg_type):\n{natl}\n*****************************\n\n"
        f"Effective Date:\n{eff_dt} (Implementation Date: {impltn_dt})\n*****************************\n\n"
        f"Publication Reference:\nPub {pub_num} - {pub_title}\n*****************************\n\n"
        f"Item / Service Description:\n{itm_desc}\n*****************************\n\n"
        f"Indication / Limitation (Coverage Criteria):\n{indctn}\n*****************************\n\n"
        f"Cross-Reference Text:\n{xref}\n*****************************\n\n"
        f"Other Text:\n{othr}\n*****************************\n\n"
        f"Benefit Categories:\n{benefit_cats}\n*****************************\n\n"
        f"Keywords:\n{keywords}\n*****************************\n\n"
        f"Revision History:\n{rev}\n*****************************\n\n"
        f"Transmittal Number: {transmittal} | Issued: {trnsmtl_dt} | URL: {trnsmtl_url}\n"
        f"Change Request Number: {chg_rqst}\n"
        f"Lab NCD: {lab_ncd} | Under Review: {under_rvw}\n"
        f"Related LCDs (ids; versions): {rlcd_ids} | {rlcd_ver}\n"
        f"Related Articles (ids; versions): {rart_ids} | {rart_ver}"
    )


def build_ncd_final(
    base_ncd: str | Path = BASE_NCD,
    base_lcd: str | Path = BASE_LCD,
    base_article: str | Path = BASE_ARTICLE,
    include_crosswalk: bool = True,
) -> pd.DataFrame:
    ncd, bnft_ref, pblctn, bnft_xref = load_ncd_sources(base_ncd)
    print(f'ncd_trkg:           {ncd.shape[0]} rows x {ncd.shape[1]} cols')
    print(f'ncd_bnft_ctgry_ref: {bnft_ref.shape[0]} rows')
    print(f'ncd_pblctn_ref:     {pblctn.shape[0]} rows')
    print(f'ncd_trkg_bnft_xref: {bnft_xref.shape[0]} rows')

    parse_ncd_dates(ncd)
    strip_ncd_text_columns(ncd)

    filtered = filter_active_ncd(ncd)
    print(f'Active NCD rows (not terminated, not retired level): {len(filtered)}')

    filtered = attach_publication(filtered, pblctn)

    bnft_tbl = build_benefit_categories(bnft_xref, bnft_ref)
    print(f'Benefit category groups: {len(bnft_tbl)}')
    filtered = filtered.merge(bnft_tbl, on=['NCD_id', 'NCD_vrsn_num'], how='left')
    filtered['benefit_categories'] = filtered['benefit_categories'].fillna('Not Available')

    def _natl_label(v):
        if pd.isna(v):
            return 'Not Available'
        if v is True or str(v).strip().lower() == 'true':
            return 'Yes'
        if v is False or str(v).strip().lower() == 'false':
            return 'No'
        return str(v)

    filtered['national_coverage'] = filtered['natl_cvrg_type'].apply(_natl_label)

    link_cols = [
        'related_lcd_ids',
        'related_lcd_versions',
        'related_article_ids',
        'related_article_versions',
    ]
    # Do NOT pre-fill these columns before merging crosswalk — pandas would create *_x / *_y
    # and we'd add blank unrelated_* columns, hiding real links (merge suffix bug).

    if include_crosswalk:
        cross = build_ncd_reverse_crosswalk(base_lcd, base_article)
        if not cross.empty:
            filtered = filtered.merge(
                cross,
                left_on=['NCD_id', 'NCD_vrsn_num'],
                right_on=['ncd_id', 'ncd_version'],
                how='left',
            )
            filtered.drop(columns=['ncd_id', 'ncd_version'], inplace=True, errors='ignore')
    for col in link_cols:
        if col not in filtered.columns:
            filtered[col] = ''
        else:
            filtered[col] = filtered[col].fillna('').astype(str).replace('nan', '')

    filtered['ncd_summary'] = filtered.apply(build_ncd_summary, axis=1)

    final = filtered[[
        'NCD_id', 'NCD_vrsn_num',
        'NCD_mnl_sect', 'NCD_mnl_sect_title',
        'cvrg_lvl_cd', 'coverage_level', 'natl_cvrg_type', 'national_coverage',
        'NCD_efctv_dt', 'NCD_impltn_dt',
        'under_rvw', 'NCD_lab',
        'publication_number', 'publication_title',
        'benefit_categories',
        *link_cols,
        'ncd_summary',
    ]].copy()

    final.rename(columns={
        'NCD_id': 'ncd_id',
        'NCD_vrsn_num': 'ncd_version',
        'NCD_mnl_sect': 'manual_section',
        'NCD_mnl_sect_title': 'title',
        'NCD_efctv_dt': 'effective_date',
        'NCD_impltn_dt': 'implementation_date',
    }, inplace=True)

    dup = final.duplicated(subset=['ncd_id', 'ncd_version']).sum()
    assert dup == 0, f'Duplicate (ncd_id, ncd_version): {dup}'

    return final


def get_ncd_by_id(df: pd.DataFrame, ncd_id: int, ncd_version: int | None = None) -> pd.DataFrame:
    """Slice the final table for one NCD (optionally one version)."""
    q = df['ncd_id'] == ncd_id
    if ncd_version is not None:
        q &= df['ncd_version'] == ncd_version
    return df.loc[q].copy()


def run(
    out_csv: str | Path = 'ncd_final_table.csv',
    base_ncd: str | Path = BASE_NCD,
    base_lcd: str | Path = BASE_LCD,
    base_article: str | Path = BASE_ARTICLE,
    include_crosswalk: bool = True,
) -> pd.DataFrame:
    final = build_ncd_final(base_ncd, base_lcd, base_article, include_crosswalk=include_crosswalk)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'\nFinal shape: {final.shape}')
    print(f'Columns: {list(final.columns)}')
    print('\n=== Coverage level distribution ===')
    print(final['coverage_level'].value_counts().to_string())
    print(f'\nUnder review: {final["under_rvw"].sum()}')
    print(f'Lab NCDs:     {final["NCD_lab"].sum()}')
    print(f'\nSaved: {out_csv}')
    s = final.iloc[0]
    print(f'\n=== Sample (ncd_id={s.ncd_id}, v{s.ncd_version}) ===')
    print('title:', repr(str(s.title))[:200])
    print('related_lcd_ids:', str(s.related_lcd_ids)[:100])
    return final


if __name__ == '__main__':
    run()
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                