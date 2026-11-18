"""Core marker-unit classification, inverse-depth clone-rate estimation, specimen dilution, and VAF gate allocation."""
import os
import struct
import numpy as np
import pandas as pd
from scipy import stats

N_ORAL = 1042
DX_TOTAL_ORAL = 693208.0
DX_TOTAL_BLOOD = 250947.0
DX_MEAN_ORAL = DX_TOTAL_ORAL / N_ORAL
GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
TRUNC = ['Nonsense', 'Frameshift', 'Essential_Splice']

# Tumour-suppressor genes with loss-of-function truncating variants included in reportable units
TSG = [
    'TP53', 'CDKN2A', 'FAT1', 'NOTCH1', 'CASP8', 'AJUBA', 'KMT2D', 'NSD1', 'ARID1A', 'PTEN', 'RB1', 'FBXW7',
    'EP300', 'CREBBP', 'ZNF750', 'TGFBR2', 'SMAD4', 'NOTCH2', 'NOTCH3', 'KDM6A', 'ARID2', 'KMT2C', 'ASXL1',
    'TET2', 'DNMT3A', 'CHEK2', 'ATM', 'PPM1D', 'NF1', 'RASA1', 'EPHA2', 'FAT2', 'FAT4', 'ZFP36L2', 'MGA',
    'BCORL1', 'KDM5C', 'RBM10', 'CIC', 'ARID1B', 'SETD2', 'STAG2', 'PIK3R1', 'B2M',
    'KEAP1', 'CUL3', 'BAP1', 'PBRM1', 'APC', 'ATRX', 'BRCA1', 'BRCA2', 'CDH1', 'NF2',
    'RNF43', 'SMARCA4', 'ZFHX3', 'FUBP1', 'NCOR1', 'LATS1', 'LATS2', 'PTCH1', 'TSC1', 'TSC2', 'ATR', 'USP9X',
    'BCOR', 'KMT2B', 'KMT2A', 'CTCF', 'GATA3', 'RUNX1', 'WT1', 'CBL', 'SH2B3', 'EZH2', 'STK11',
    'VHL', 'MEN1', 'DICER1',
]


def load_normal():
    norm_df = pd.read_pickle('work/normal_annot.pkl')
    norm_df['k'] = (norm_df.bam_mut - norm_df.times_called).clip(lower=0)
    norm_df['nn'] = norm_df.bam_cov - norm_df.duplex_cov
    norm_df['uv'] = norm_df.k / norm_df.nn
    return norm_df


def _parse_xls_hotspots(path):
    """Extract (Hugo_Symbol, Amino_Acid_Position) pairs from the first worksheet of a legacy .xls workbook."""
    with open(path, 'rb') as fh:
        data = fh.read()
    sec_size = 1 << struct.unpack_from('<H', data, 30)[0]
    dir_sec = struct.unpack_from('<I', data, 48)[0]
    difat = [s for s in struct.unpack_from('<109I', data, 76) if s < 0xFFFFFFFC]
    fat = []
    for s in difat:
        fat.extend(struct.unpack_from(f'<{sec_size // 4}I', data, (s + 1) * sec_size))

    def read_chain(start):
        out = bytearray()
        cur = start
        while cur < 0xFFFFFFFC:
            out.extend(data[(cur + 1) * sec_size : (cur + 2) * sec_size])
            cur = fat[cur]
        return bytes(out)

    dir_bytes = read_chain(dir_sec)
    wb_stream = None
    for offset in range(0, len(dir_bytes), 128):
        nlen = struct.unpack_from('<H', dir_bytes, offset + 64)[0]
        name = dir_bytes[offset : offset + nlen - 2].decode('utf-16le', errors='ignore')
        if name in ('Workbook', 'Book'):
            st0, sz = struct.unpack_from('<II', dir_bytes, offset + 116)
            wb_stream = read_chain(st0)[:sz]
            break
    if wb_stream is None:
        raise RuntimeError(f'Workbook stream not found in {path}')

    pos = 0
    sst = []
    sheet_idx = -1
    cells = {}
    while pos < len(wb_stream):
        rec_type, rec_len = struct.unpack_from('<HH', wb_stream, pos)
        pos += 4
        chunks = [wb_stream[pos : pos + rec_len]]
        pos += rec_len
        while pos < len(wb_stream) and struct.unpack_from('<H', wb_stream, pos)[0] == 0x3C:
            _, cont_len = struct.unpack_from('<HH', wb_stream, pos)
            pos += 4
            chunks.append(wb_stream[pos : pos + cont_len])
            pos += cont_len
        if rec_type == 0xFC:
            _, n_uniq = struct.unpack_from('<II', chunks[0], 0)
            ptr = [0, 8]

            def read_bytes(n_bytes):
                buf = bytearray()
                while n_bytes > 0:
                    avail = len(chunks[ptr[0]]) - ptr[1]
                    take = min(n_bytes, avail)
                    buf.extend(chunks[ptr[0]][ptr[1] : ptr[1] + take])
                    ptr[1] += take
                    n_bytes -= take
                    if n_bytes > 0:
                        ptr[0] += 1
                        ptr[1] = 0
                return bytes(buf)

            for _ in range(n_uniq):
                if ptr[1] >= len(chunks[ptr[0]]):
                    ptr[0] += 1
                    ptr[1] = 0
                slen = struct.unpack_from('<H', read_bytes(2))[0]
                flags = read_bytes(1)[0]
                rt_runs = struct.unpack_from('<H', read_bytes(2))[0] if (flags & 0x08) else 0
                ext_sz = struct.unpack_from('<I', read_bytes(4))[0] if (flags & 0x04) else 0
                chars = []
                rem = slen
                is16 = bool(flags & 0x01)
                while rem > 0:
                    if ptr[1] >= len(chunks[ptr[0]]):
                        ptr[0] += 1
                        is16 = bool(chunks[ptr[0]][0] & 0x01)
                        ptr[1] = 1
                    avail_chars = (len(chunks[ptr[0]]) - ptr[1]) // (2 if is16 else 1)
                    take = min(rem, avail_chars)
                    raw = chunks[ptr[0]][ptr[1] : ptr[1] + take * (2 if is16 else 1)]
                    ptr[1] += len(raw)
                    rem -= take
                    chars.append(raw.decode('utf-16le' if is16 else 'latin1'))
                if rt_runs:
                    read_bytes(4 * rt_runs)
                if ext_sz:
                    read_bytes(ext_sz)
                sst.append(''.join(chars))
        elif rec_type == 0x809:
            if struct.unpack_from('<H', chunks[0], 2)[0] == 0x10:
                sheet_idx += 1
        elif sheet_idx == 0:
            blk = chunks[0]
            if rec_type == 0xFD:
                r_i, c_i, _, s_i = struct.unpack_from('<HHHI', blk, 0)
                cells[(r_i, c_i)] = sst[s_i]
            elif rec_type == 0x203:
                r_i, c_i, _, val = struct.unpack_from('<HHHd', blk, 0)
                cells[(r_i, c_i)] = val
            elif rec_type == 0x27E:
                r_i, c_i, _, rk = struct.unpack_from('<HHHI', blk, 0)
                val = (rk >> 2) if (rk & 2) else struct.unpack('<d', struct.pack('<II', 0, rk & ~3))[0]
                if rk & 1:
                    val /= 100.0
                cells[(r_i, c_i)] = val

    max_row = max(r_i for r_i, _ in cells)
    pairs = set()
    for r_i in range(1, max_row + 1):
        gene = cells.get((r_i, 0))
        aa_pos = cells.get((r_i, 1))
        if gene and aa_pos is not None:
            try:
                pairs.add((str(gene), int(float(aa_pos))))
            except ValueError:
                pass
    return pairs


_HOTSPOTS_CACHE = None
_FULL_GENES_CACHE = None


def hotspots():
    global _HOTSPOTS_CACHE
    if _HOTSPOTS_CACHE is None:
        xlsx_path = 'data/hotspots/hotspots_v2.xlsx'
        xls_path = 'data/hotspots/hotspots_v2.xls'
        if os.path.exists(xlsx_path):
            hs_df = pd.read_excel(xlsx_path, sheet_name='SNV-hotspots')
            hs_df = hs_df[pd.to_numeric(hs_df.Amino_Acid_Position, errors='coerce').notna()]
            _HOTSPOTS_CACHE = set(zip(hs_df.Hugo_Symbol, hs_df.Amino_Acid_Position.astype(int)))
        elif os.path.exists(xls_path):
            _HOTSPOTS_CACHE = _parse_xls_hotspots(xls_path)
        else:
            raise FileNotFoundError('Expected data/hotspots/hotspots_v2.xls or data/hotspots/hotspots_v2.xlsx')
    return _HOTSPOTS_CACHE


def full_genes():
    """Panel genes with full coding coverage in Lawson et al. 2025 (excludes 36 hotspot-only baited targets)."""
    global _FULL_GENES_CACHE
    if _FULL_GENES_CACHE is None:
        if os.path.exists('work/panel_genes.tsv'):
            pg = pd.read_csv('work/panel_genes.tsv', sep='\t', dtype=str)
            genes = pg.loc[pg.target_type != 'Hotspot', 'gene'].replace(
                {'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'}
            )
            _FULL_GENES_CACHE = set(genes.dropna())
        else:
            _FULL_GENES_CACHE = set(TSG) - {'CDH1', 'EZH2', 'DICER1'}
    return _FULL_GENES_CACHE


def classify(df, gcol='gene'):
    """Assign marker unit and clinical reportability flags to annotated somatic variant rows."""
    hs_set = hotspots()
    fg_set = full_genes()
    genes = df[gcol]
    imp = df.impact
    codon = pd.to_numeric(df.codon, errors='coerce')
    is_trunc = imp.isin(TRUNC)
    is_tsg = genes.isin(TSG) & genes.isin(fg_set)
    is_hs = np.array([(g_nm, int(c_pos)) in hs_set if pd.notna(c_pos) else False for g_nm, c_pos in zip(genes, codon)])
    unit = pd.Series(index=df.index, dtype=object)
    unit[is_trunc & is_tsg] = genes[is_trunc & is_tsg] + ':trunc'
    is_mis = imp.isin(['Missense', 'Inframe_indel'])
    unit[is_mis & (genes == 'TP53')] = 'TP53:mis'
    unit[is_mis & (genes == 'CDKN2A')] = 'CDKN2A:mis'
    unit[is_mis & is_hs & ~genes.isin(['TP53', 'CDKN2A'])] = genes[is_mis & is_hs & ~genes.isin(['TP53', 'CDKN2A'])] + ':hotspot'
    unit[imp == 'Promoter_hotspot'] = 'TERT:promoter'
    out = df.copy()
    out['unit'] = unit
    out['reportable'] = unit.notna()
    out['nonsyn'] = ~imp.isin(['Synonymous', 'noncoding', 'refmismatch', 'other'])
    return out


def gene_or_prom_dx(norm_df, N=N_ORAL, pseudo_sites=10.0):
    """Harmonic-mean cumulative duplex coverage across N donors per coding gene and TERT:promoter,
    shrunk toward panel mean DX_MEAN_ORAL with pseudo-weight of 10 called sites."""
    sub = norm_df[norm_df.gene.notna()].copy()
    loc = np.where(sub.impact == 'Promoter_hotspot', 'TERT:promoter', sub.gene.astype(str))
    inv_dc = 1.0 / sub.duplex_cov.clip(lower=50.0).values
    sum_inv = pd.Series(inv_dc, index=sub.index).groupby(loc).sum()
    cnt = pd.Series(1.0, index=sub.index).groupby(loc).sum()
    dx = N * (cnt + pseudo_sites) / (sum_inv + pseudo_sites / DX_MEAN_ORAL)
    return dx.to_dict()


def lam_table(
    norm_df,
    by='unit',
    grid=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05),
    N=N_ORAL,
    subset=None,
    boot=None,
    min_elig=30,
    depth_correct=True,
    minreads=3,
    use_consistency=True,
):
    """Horvitz-Thompson inverse-depth background clone-rate estimator across VAF thresholds."""
    sub = norm_df if subset is None else norm_df[subset]
    sub = sub[sub[by].notna()]
    bw = np.ones(len(sub), dtype=float) if boot is None else boot.poisson(1, len(sub)).astype(float)
    codes, uniques = pd.factorize(sub[by].values, sort=True)
    n_groups = len(uniques)
    tot = np.bincount(codes, weights=bw, minlength=n_groups)

    snv_mask = (sub.type == 'snv').values
    nn_vals = sub.nn.values
    uv_vals = sub.uv.values
    k_vals = sub.k.values
    inv_d = 1.0 / sub.duplex_cov.clip(lower=50.0).values
    exp_dup = (sub.duplex_cov * sub.uv).values
    cons = (
        (stats.poisson.cdf(sub.times_called.values, np.clip(exp_dup, 1e-9, None)) >= 1e-3)
        if use_consistency
        else np.ones(len(sub), dtype=bool)
    )
    p_det = 1.0 - np.exp(-exp_dup)
    inv_p = 1.0 / np.clip(p_det, 0.05, 1.0)

    g_snv = np.bincount(codes, weights=snv_mask * bw, minlength=n_groups)
    g_inv_all = np.bincount(codes, weights=np.where(snv_mask, inv_d * bw, 0.0), minlength=n_groups)

    out = {}
    for t in grid:
        elig = snv_mask & (nn_vals >= minreads / t)
        hit = elig & (uv_vals >= t) & (k_vals >= minreads) & cons
        weights = np.where(hit, inv_p, 0.0)
        w_sum = np.bincount(codes, weights=weights * bw, minlength=n_groups)
        if depth_correct:
            inv_el = np.where(elig, inv_d * bw, 0.0)
            q_global = inv_el.sum() / max((snv_mask * inv_d * bw).sum(), 1e-9)
            g_inv_el = np.bincount(codes, weights=inv_el, minlength=n_groups)
            prior_snvs = 20.0
            q_unit = (g_inv_el + prior_snvs * (q_global / DX_MEAN_ORAL)) / (g_inv_all + prior_snvs / DX_MEAN_ORAL)
            e_corr = g_snv * q_unit
            rate_global = (weights * bw).sum() / max((snv_mask * bw).sum() * q_global, 1.0)
            w_prior = np.maximum(0.0, float(min_elig) - e_corr)
            shape = (w_sum + w_prior * rate_global) / np.maximum(e_corr, float(min_elig))
        else:
            e_raw = np.bincount(codes, weights=elig * bw, minlength=n_groups)
            shape_global = (weights * bw).sum() / max((elig * bw).sum(), 1.0)
            shape = np.where(e_raw >= min_elig, w_sum / np.maximum(e_raw, 1.0), np.nan)
            shape = np.where(np.isnan(shape), (w_sum + shape_global * min_elig) / (e_raw + min_elig), shape)
        out[t] = (shape * tot) / N

    lam_df = pd.DataFrame(out, index=uniques)
    vals = np.maximum.accumulate(lam_df.values[:, ::-1], axis=1)[:, ::-1]
    return pd.DataFrame(vals, index=lam_df.index, columns=lam_df.columns)


def unit_lambda(norm_df, units=None, grid=GRID, boot=None, **kw):
    """Expected background clones per donor with VAF >= t for each reportable marker unit."""
    lam_df = lam_table(norm_df[norm_df.reportable], by='unit', grid=tuple(grid), boot=boot, **kw)
    if units is not None:
        lam_df = lam_df.reindex(units).fillna(0.0)
    return lam_df


def unit_molec(norm_df, units=None, locus_correct=True):
    rep = norm_df[norm_df.reportable]
    tc_sum = rep.groupby('unit').times_called.sum()
    if locus_correct:
        dx_map = gene_or_prom_dx(norm_df)
        dxs = pd.Series({u: dx_map.get(u if u == 'TERT:promoter' else u.split(':')[0], DX_TOTAL_ORAL) for u in tc_sum.index})
        mol = tc_sum / dxs
    else:
        mol = tc_sum / DX_TOTAL_ORAL
    return mol.reindex(units).fillna(0.0) if units is not None else mol


def tumour_units(mut_df, sids):
    sub = mut_df[mut_df.reportable & mut_df.sid.isin(sids)]
    return (
        sub.groupby('sid').unit.agg(lambda x: sorted(set(x)))
        .reindex(sorted(sids))
        .apply(lambda x: x if isinstance(x, list) else [])
    )


def tumour_hit_counts(mut_df, sids, units_set):
    """Per-sample count of reportable mutations within units_set (for 2-hit tumour coverage)."""
    sub = mut_df[mut_df.reportable & mut_df.sid.isin(sids) & mut_df.unit.isin(units_set)]
    return sub.groupby('sid').size().reindex(sorted(sids)).fillna(0).astype(int)


def msk_panel_gene_sets():
    """Infer cumulative assayed gene sets for MSK-IMPACT341/410/468/505 across MSK HNSCC mutation calls."""
    hm = pd.read_csv('data/cbio/hn_mutations.tsv', sep='\t', low_memory=False)
    msk_studies = [s for s in hm.study.unique() if 'msk' in s]
    sm = pd.concat(
        [pd.read_csv(f'data/cbio/{s}_hn_samples.tsv', sep='\t', index_col=0, low_memory=False).assign(study=s) for s in msk_studies]
    ).copy()
    sm['sid'] = sm.index
    mm = hm[hm.study.isin(msk_studies)].merge(sm[['sid', 'study', 'GENE_PANEL']], left_on=['sampleId', 'study'], right_on=['sid', 'study'])
    g341 = set(mm[mm.GENE_PANEL == 'IMPACT341']['gene.hugoGeneSymbol'].dropna()) | {'TERT'}
    g410 = g341 | set(mm[mm.GENE_PANEL == 'IMPACT410']['gene.hugoGeneSymbol'].dropna())
    g468 = g410 | set(mm[mm.GENE_PANEL == 'IMPACT468']['gene.hugoGeneSymbol'].dropna())
    g505 = g468 | set(mm[mm.GENE_PANEL == 'IMPACT505']['gene.hugoGeneSymbol'].dropna())
    return {'IMPACT341': g341, 'IMPACT410': g410, 'IMPACT468': g468, 'IMPACT505': g505}


def resolve_msk_panel(sid_series, panel_series):
    suf_map = {'IM3': 'IMPACT341', 'IM5': 'IMPACT410', 'IM6': 'IMPACT468', 'IM7': 'IMPACT505'}
    out = []
    for sid, pnl in zip(sid_series.astype(str), panel_series.astype(str)):
        if pnl in ('IMPACT341', 'IMPACT410', 'IMPACT468', 'IMPACT505'):
            out.append(pnl)
        else:
            tag = sid.split('-')[-1] if '-' in sid else ''
            out.append(suf_map.get(tag, 'IMPACT410'))
    return pd.Series(out, index=sid_series.index)


def platform_unit_prevalence(mut_df, sample_df, units):
    """Compute platform-aware OSCC prevalence per marker unit across TCGA (n=310) and MSK (n=182),
    excluding unassayed gene-cohort pairs from denominators."""
    oral_t = sorted(sample_df[(sample_df.cohort == 'TCGA') & sample_df.oral].sid)
    sm_msk = sample_df[(sample_df.cohort == 'MSK') & sample_df.oral].copy()
    sm_msk['resolved_panel'] = resolve_msk_panel(sm_msk.sid, sm_msk.panel)
    oral_m = sorted(sm_msk.sid)
    pg_sets = msk_panel_gene_sets()

    mt = mut_df[mut_df.reportable & mut_df.sid.isin(oral_t)]
    mm = mut_df[mut_df.reportable & mut_df.sid.isin(oral_m)]
    hits_t = mt.groupby('unit').sid.nunique().to_dict()
    hits_m = mm.groupby('unit').sid.nunique().to_dict()

    panel_counts = sm_msk.resolved_panel.value_counts().to_dict()
    rows = []
    for u in units:
        gene = u.split(':')[0]
        if u == 'TERT:promoter':
            n_t, h_t = 0, 0
        else:
            n_t, h_t = len(oral_t), hits_t.get(u, 0)
        n_m = sum(cnt for pnl, cnt in panel_counts.items() if gene in pg_sets.get(pnl, set()))
        h_m = hits_m.get(u, 0)
        p_t = h_t / n_t if n_t > 0 else np.nan
        p_m = h_m / n_m if n_m > 0 else np.nan
        prev = (h_t + h_m) / (n_t + n_m) if (n_t + n_m) > 0 else 0.0
        rows.append((u, n_t, h_t, p_t, n_m, h_m, p_m, prev))
    df = pd.DataFrame(
        rows,
        columns=['unit', 'n_TCGA_assayed', 'hits_TCGA', 'prev_TCGA', 'n_MSK_assayed', 'hits_MSK', 'prev_MSK', 'prev'],
    ).set_index('unit')
    return df, pg_sets['IMPACT468']


def lam_interp_arr(y_row, t, g_arr, tail_from=0.02):
    y = y_row.copy()
    for j in range(len(y) - 1):
        if y[j] > 0 and y[j] * N_ORAL < 15.0:
            y[j + 1] = min(y[j + 1], y[j] * (g_arr[j] / g_arr[j + 1]))

    def emp(tv):
        if tv >= g_arr[-1]:
            return float(y[-1] * (g_arr[-1] / tv) ** 2.0)
        if tv <= g_arr[0]:
            slope = np.log(max(y[0], 1e-12) / max(y[1], 1e-12)) / np.log(g_arr[1] / g_arr[0]) if y[1] > 0 else 2.0
            return float(y[0] * (g_arr[0] / tv) ** min(max(slope, 0.5), 3.0))
        idx = int(np.searchsorted(g_arr, tv, side='right')) - 1
        if y[idx] <= 0:
            return 0.0
        y0, y1 = y[idx], max(y[idx + 1], 1e-12)
        return float(
            np.exp(
                np.log(y0)
                + (np.log(tv) - np.log(g_arr[idx])) * (np.log(y1) - np.log(y0)) / (np.log(g_arr[idx + 1]) - np.log(g_arr[idx]))
            )
        )

    est = emp(t)
    g_list = list(g_arr)
    if 0.005 in g_list and tail_from in g_list:
        y05 = float(y[g_list.index(0.005)])
        y10 = float(y[g_list.index(0.01)]) if 0.01 in g_list else 0.0
        y2 = float(y[g_list.index(tail_from)])
        if y2 > 0 and y05 > 0 and t > tail_from:
            slope = min(max(np.log(y05 / y2) / np.log(tail_from / 0.005), 1.5), 3.0)
            est = max(est, y2 * (tail_from / t) ** slope)
        elif y2 == 0 and y10 > 0 and y05 > 0 and t > 0.01:
            slope = min(max(np.log(y05 / y10) / np.log(0.01 / 0.005), 1.5), 3.0)
            est = max(est, y10 * (0.01 / t) ** slope)
        elif y2 == 0 and y10 == 0 and y05 > 0 and t > 0.005:
            est = max(est, y05 * (0.005 / t) ** 2.0)
    return float(est)


def lam_interp(lam_row, t, grid=GRID, tail_from=0.02):
    """Log-log interpolation of cumulative background lambda(t), bounding sparse bins (<15 expected cohort clones)
    by a 1/t envelope and extrapolating above tail_from (2% VAF) with a power-law tail."""
    g_arr = np.array(grid, float)
    y_row = np.array([lam_row[x] for x in grid], float)
    return lam_interp_arr(y_row, t, g_arr, tail_from=tail_from)


def dilute(lam_df, k, grid=GRID, mol=None):
    """Background clone rate under k-fold dilution: lambda_k(t) = min(k * lambda_1(k*t), lambda_1(t), mol/t),
    isotonised across VAF thresholds."""
    src_grid = list(lam_df.columns)
    out_grid = list(grid)
    if k == 1 and out_grid == src_grid:
        return lam_df.copy()
    g_arr = np.array(src_grid, float)
    col_idx = {x: j for j, x in enumerate(src_grid)}
    lam_vals = lam_df.values
    n_u = len(lam_df.index)
    n_g = len(out_grid)
    out_arr = np.empty((n_u, n_g), dtype=float)
    m_caps = np.array([float(mol.get(u, np.inf)) if mol is not None else np.inf for u in lam_df.index], dtype=float)
    for i in range(n_u):
        y_row = lam_vals[i]
        m_cap = m_caps[i]
        for j, t in enumerate(out_grid):
            val = k * lam_interp_arr(y_row, k * t, g_arr)
            if k > 1:
                ref_val = float(y_row[col_idx[t]]) if t in col_idx else lam_interp_arr(y_row, t, g_arr)
                if ref_val < val:
                    val = ref_val
            if np.isfinite(m_cap):
                cap = m_cap / t
                if cap < val:
                    val = cap
            out_arr[i, j] = val
    vals = np.maximum.accumulate(out_arr[:, ::-1], axis=1)[:, ::-1]
    return pd.DataFrame(vals, index=lam_df.index, columns=out_grid)


class Signal:
    """Lognormal salivary tumour shedding model f ~ Lognormal(ln(median), sigma)."""

    def __init__(self, median, sigma):
        self.mu = np.log(median)
        self.s = sigma

    def S(self, t):
        return float(1.0 - stats.norm.cdf((np.log(t) - self.mu) / self.s)) if np.isfinite(t) else 0.0


def evaluate(tau, lam_df, tu_list, sig):
    """Evaluate per-unit threshold dictionary tau -> (tumour_sens, FP, lambda, pos_cancer, youden_J)."""
    lam = sum(float(lam_df.loc[u, t]) for u, t in tau.items() if u in lam_df.index and np.isfinite(t))
    sens = float(np.mean([sig.S(min([tau.get(u, np.inf) for u in us], default=np.inf)) for us in tu_list]))
    fp = float(1.0 - np.exp(-lam))
    pos_cancer = float(1.0 - (1.0 - sens) * (1.0 - fp))
    youden_j = float(sens * (1.0 - fp))
    return sens, fp, lam, pos_cancer, youden_j


def optimise(lam_df, tu_list, sig, lod, fp_max, grid=GRID):
    """Greedy marginal sensitivity-per-background-cost allocator under healthy false-positive budget fp_max."""
    grid = [g for g in grid if g >= lod]
    units = sorted(set(u for us in tu_list for u in us) & set(lam_df.index))
    tau = {}
    n_tu = len(tu_list)
    cur = np.full(n_tu, np.inf)
    scur = np.zeros(n_tu)
    lam = 0.0
    lam_max = -np.log(1.0 - fp_max)
    smap = {t: sig.S(t) for t in grid}
    idx = {u: np.array([u in us for us in tu_list], dtype=bool) for u in units}
    while True:
        best = None
        for u in units:
            tcur = tau.get(u, np.inf)
            l_cur = float(lam_df.loc[u, tcur]) if np.isfinite(tcur) else 0.0
            iu = idx[u]
            for t in grid:
                if t >= tcur:
                    continue
                dl = float(lam_df.loc[u, t]) - l_cur
                if lam + dl > lam_max:
                    continue
                mask = iu & (t < cur)
                if not mask.any():
                    continue
                ds = float((smap[t] - scur[mask]).sum()) / n_tu
                if ds <= 1e-9:
                    continue
                score = ds / (dl + 1e-5)
                if best is None or score > best[0]:
                    best = (score, u, t, dl, ds)
        if best is None:
            break
        _, u, t, dl, ds = best
        tau[u] = t
        lam += dl
        mask = idx[u] & (t < cur)
        cur[mask] = t
        scur[mask] = smap[t]
    return tau
