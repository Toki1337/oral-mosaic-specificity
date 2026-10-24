# Normal oral epithelial background clone-rate tables, marker-unit tiering, Japanese replication, and swab specificity curves
import os
import sys
sys.path.insert(0, 'scripts/lib')
import numpy as np
import pandas as pd
import json
from core import (
    lam_table,
    DX_TOTAL_ORAL,
    GRID,
    N_ORAL,
    dilute,
    gene_or_prom_dx,
    platform_unit_prevalence,
    tumour_hit_counts,
    tumour_units,
    unit_lambda,
    unit_molec,
)
from scipy import stats
from scipy.optimize import brentq


def estimate_background_tables():
    os.makedirs('results', exist_ok=True)
    pd.set_option('display.width', 250)
    n = pd.read_pickle('work/normal_cls.pkl')
    n['gene_ns'] = np.where(n.nonsyn | (n.impact == 'Promoter_hotspot'), n.gene, None)
    Lg = lam_table(n, by='gene_ns')
    Lu = lam_table(n, by='unit')
    Lu.to_csv('results/lambda_units.tsv', sep='\t')
    Lg.to_csv('results/lambda_genes.tsv', sep='\t')
    show_units = [
        'TP53:mis', 'TP53:trunc', 'NOTCH1:trunc', 'FAT1:trunc', 'CDKN2A:trunc',
        'CDKN2A:mis', 'TERT:promoter', 'PIK3CA:hotspot', 'HRAS:hotspot',
        'CASP8:trunc', 'PPM1D:trunc',
    ]
    print(Lu.loc[show_units].round(4).to_string())


def assign_marker_tiers():
    pd.set_option('display.width', 250)
    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    TUt = list(tumour_units(M, oralT))
    TUm = list(tumour_units(M, oralM))

    G = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    L = unit_lambda(n, grid=G)
    allu = sorted(set(u for us in TUt + TUm for u in us) | set(L.index))
    L = L.reindex(allu).fillna(0.0)
    mol = unit_molec(n, allu)

    # Platform-aware prevalence and single-molecule / LoD likelihood ratios across all units
    prev_df, msk468_genes = platform_unit_prevalence(M, S, allu)
    dx_map = gene_or_prom_dx(n)
    dx_eff_series = pd.Series(
        [dx_map.get('TERT:promoter' if u == 'TERT:promoter' else u.split(':')[0], DX_TOTAL_ORAL) for u in allu],
        index=allu,
    )
    T = pd.DataFrame({
        'n_TCGA_assayed': prev_df.n_TCGA_assayed,
        'hits_TCGA': prev_df.hits_TCGA,
        'prev_TCGA': prev_df.prev_TCGA,
        'n_MSK_assayed': prev_df.n_MSK_assayed,
        'hits_MSK': prev_df.hits_MSK,
        'prev_MSK': prev_df.prev_MSK,
        'prev': prev_df.prev,
        'dx_eff': dx_eff_series.round(1),
        'molec_per_1000GE': 1000.0 * mol,
        'lam0.1%': L[0.001],
        'lam0.2%': L[0.002],
        'lam0.5%': L[0.005],
        'lam1%': L[0.01],
    })
    T['LR_single_mol_1000GE'] = T.prev / (1.0 - np.exp(-(T.molec_per_1000GE + 1.0 / N_ORAL)))
    T['LR@0.2%'] = T.prev / (1.0 - np.exp(-(T['lam0.2%'] + 1.0 / N_ORAL)))
    T['LR@1%'] = T.prev / (1.0 - np.exp(-(T['lam1%'] + 1.0 / N_ORAL)))

    # Quantitative marker-unit tier assignment rule:
    # Tier A: OSCC prevalence >= 2.0% AND single-molecule LR (1,000 GE) >= 0.50
    # Tier B (threshold-dependent): LR (1,000 GE) >= 0.15 and not Tier A
    # Tier C (background-dominated): LR (1,000 GE) < 0.15
    def assign_tier(row):
        if row['prev'] >= 0.02 and row['LR_single_mol_1000GE'] >= 0.50:
            return 'Tier A'
        if row['LR_single_mol_1000GE'] >= 0.15:
            return 'Tier B'
        return 'Tier C'

    T['tier'] = [assign_tier(row) for _, row in T.iterrows()]
    T.index.name = 'unit'
    T.to_csv('results/unit_likelihood_ratios.tsv', sep='\t')

    tierA = sorted(T.index[T.tier == 'Tier A'])
    print('Tier A units (quantitative rule: prev>=2.0% & LR_1000GE>=0.50):', len(tierA), tierA)

    gene = lambda u: u.split(':')[0]
    P = {}
    P['TP53 only'] = [u for u in allu if gene(u) == 'TP53']
    P['Naive core-7'] = [u for u in allu if gene(u) in ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8']]
    P['Naive all reportable'] = allu
    P['Background-aware Tier A'] = tierA
    P['Tier A + TP53'] = tierA + ['TP53:trunc', 'TP53:mis']


    def cover1(units, TU):
        uset = set(units)
        return float(np.mean([len(set(us) & uset) >= 1 for us in TU]))


    def cover2(units, sids):
        return float((tumour_hit_counts(M, sids, set(units)) >= 2).mean())


    rows = []
    for nm, us in P.items():
        r = dict(
            panel=nm,
            n_units=len(us),
            cov_MSK=cover1(us, TUm),
            cov_TCGA=cover1(us, TUt),
            cov2_MSK=cover2(us, oralM),
            cov2_TCGA=cover2(us, oralT),
            molec_per_1000GE=1000.0 * mol.reindex(us).sum(),
        )
        for D in (1000, 10000):
            r[f'FP_single_molecule_{D}GE'] = 1.0 - np.exp(-D * mol.reindex(us).sum())
        for t in G:
            lam = L.loc[us, t].sum()
            r[f'FP@{t * 100:g}%'] = 1.0 - np.exp(-lam)
            r[f'FP2hit@{t * 100:g}%'] = 1.0 - np.exp(-lam) * (1.0 + lam)
        rows.append(r)

    R = pd.DataFrame(rows)
    R.to_csv('results/panel_rules.tsv', sep='\t', index=False)

    # Cutoff robustness across single-molecule LR thresholds at OSCC prevalence >= 2.0%
    cut_rows = []
    for lr_cut, label in [(1.0, 'Strict (LR >= 1.0, prev >= 2%)'), (0.5, 'Primary Tier A (LR >= 0.5, prev >= 2%)'), (0.3, 'Permissive (LR >= 0.3, prev >= 2%)')]:
        us_c = sorted(T.index[(T.prev >= 0.02) & (T.LR_single_mol_1000GE >= lr_cut)])
        m_sum = float(mol.reindex(us_c).sum())
        cr = dict(
            rule=label,
            LR_cutoff=lr_cut,
            prev_cutoff=0.02,
            n_units=len(us_c),
            cov_MSK=cover1(us_c, TUm),
            cov_TCGA=cover1(us_c, TUt),
            molec_per_1000GE=1000.0 * m_sum,
            FP_single_molecule_1000GE=1.0 - np.exp(-1000.0 * m_sum),
            FP_0p1pct=1.0 - np.exp(-float(L.loc[us_c, 0.001].sum())),
            FP_0p2pct=1.0 - np.exp(-float(L.loc[us_c, 0.002].sum())),
            FP_0p5pct=1.0 - np.exp(-float(L.loc[us_c, 0.005].sum())),
            FP_1p0pct=1.0 - np.exp(-float(L.loc[us_c, 0.01].sum())),
            units='; '.join(us_c),
        )
        cut_rows.append(cr)
    pd.DataFrame(cut_rows).to_csv('results/tier_cutoff_sensitivity.tsv', sep='\t', index=False)
    print(R[['panel', 'n_units', 'cov_MSK', 'cov_TCGA', 'cov2_MSK', 'cov2_TCGA', 'molec_per_1000GE', 'FP_single_molecule_1000GE']].round(3).to_string())
    print(R[['panel'] + [f'FP@{t * 100:g}%' for t in G]].round(4).to_string())
    print(R[['panel'] + [f'FP2hit@{t * 100:g}%' for t in G]].round(4).to_string())

    show = tierA + ['TP53:trunc', 'TP53:mis', 'FAT1:trunc', 'NOTCH1:trunc', 'NOTCH1:hotspot', 'KMT2D:trunc', 'AJUBA:trunc', 'NSD1:trunc', 'EP300:hotspot', 'PPM1D:trunc', 'CHEK2:trunc', 'ATM:trunc', 'NOTCH2:trunc', 'RAC1:hotspot']
    show = [u for u in show if u in T.index]
    print(T.loc[show, ['prev_TCGA', 'prev_MSK', 'prev', 'molec_per_1000GE', 'lam0.1%', 'lam0.2%', 'lam1%', 'LR_single_mol_1000GE', 'LR@0.2%', 'LR@1%', 'tier']].round(4).to_string())


def validate_japanese_cohort():
    pd.set_option('display.width', 250)
    f = 'data/ext_assays/yokoyama2025/scitranslmed.adq6740_Suppl_Tables.xlsx'
    s7 = pd.read_excel(f, sheet_name='Table S7', header=1)
    s7 = s7[s7.Gene.notna()].copy()
    for c in ['n_syn', 'n_mis', 'n_non', 'n_spl', 'n_ind']:
        s7[c] = pd.to_numeric(s7[c], errors='coerce')
    s7 = s7.dropna(subset=['n_mis'])
    s7['n_nonsyn'] = s7.n_mis + s7.n_non + s7.n_spl + s7.n_ind
    s7['Gene'] = s7['Gene'].replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
    # Keep canonical CDKN2A (p16INK4a) and drop redundant p14ARF row to avoid double-counting overlapping exons
    s7 = s7[s7.Gene != 'CDKN2A_ARF'].copy()

    s9 = pd.read_excel(f, sheet_name='Table S9', header=1)
    swab_counts = s9['Swab size'].value_counts().to_dict()
    print(swab_counts, len(s9))
    NS = 707
    s7['per_swab'] = s7.n_nonsyn / NS

    n = pd.read_pickle('work/normal_cls.pkl')
    n['gene_ns'] = np.where(n.nonsyn, n.gene, None)
    Lg = lam_table(n, by='gene_ns', grid=(0.001, 0.0016, 0.002, 0.005, 0.01))
    s7 = s7.set_index('Gene')
    s7['lawson_ge0.16'] = Lg[0.0016].reindex(s7.index)
    s7['lawson_all_per_person'] = n[n.nonsyn].groupby('gene').size().reindex(s7.index) / N_ORAL
    v = s7.dropna(subset=['lawson_ge0.16'])
    v = v[v['lawson_ge0.16'] > 0].copy()

    print(v[['n_nonsyn', 'per_swab', 'lawson_ge0.16', 'lawson_all_per_person']].sort_values('per_swab', ascending=False).round(4).to_string())
    print('genes compared', len(v))
    print('Spearman (Yokoyama per-swab vs Lawson lambda>=0.16%):', stats.spearmanr(v.per_swab, v['lawson_ge0.16']))
    print('Pearson log-log:', stats.pearsonr(np.log10(v.per_swab), np.log10(v['lawson_ge0.16'])))
    print('share NOTCH1/TP53/CHEK2 Yokoyama:', (v.per_swab / v.per_swab.sum()).loc[['NOTCH1', 'TP53', 'CHEK2']].round(3).to_dict(),
          ' Lawson:', (v['lawson_ge0.16'] / v['lawson_ge0.16'].sum()).loc[['NOTCH1', 'TP53', 'CHEK2']].round(3).to_dict())
    ratio = float(v.per_swab.sum() / v['lawson_ge0.16'].sum())
    print('total per swab Yokoyama', v.per_swab.sum(), ' Lawson', v['lawson_ge0.16'].sum(), ' ratio', ratio, ' median gene ratio', (v.per_swab / v['lawson_ge0.16']).median())

    # Swab-size means from Yokoyama paired within-donor regressions (fig. S5A: m28 = 7.5 + 0.77*m20, m254 = 2.3 + 0.64*m20)
    tot_all_muts = float((s7.n_syn + s7.n_nonsyn).sum())
    mean_all_per_swab = tot_all_muts / NS
    n_20 = int(swab_counts.get('20mm2', 227))
    n_28 = int(swab_counts.get('28mm2', 238))
    n_254 = int(swab_counts.get('254mm2', 242))
    # Rescale paired regression intercepts to deduplicated mutation total
    dedup_scale = tot_all_muts / 23544.0
    m20 = (tot_all_muts - n_28 * 7.5 * dedup_scale - n_254 * 2.3 * dedup_scale) / (n_20 + 0.77 * n_28 + 0.64 * n_254)
    m28 = 7.5 * dedup_scale + 0.77 * m20
    m254 = 2.3 * dedup_scale + 0.64 * m20
    swab_ratio_254_to_20 = float(m254 / m20)
    print(f'Paired-regression deduplicated swab means: 20mm2={m20:.2f}, 28mm2={m28:.2f}, 254mm2={m254:.2f} (254/20 ratio={swab_ratio_254_to_20:.3f} across 12.7x area change)')

    # Negative Binomial dispersion r across Yokoyama:
    # (1) Covariate-adjusted residual variance from Table S11 Fig. 1C linear mixed model
    s11 = pd.read_excel(f, sheet_name='Table S11')
    grp_col = int(np.flatnonzero(s11.iloc[1].astype(str).str.strip() == 'Groups')[0])
    var_col = int(np.flatnonzero(s11.iloc[1].astype(str).str.strip() == 'Variance')[0])
    res_row = int(np.flatnonzero(s11.iloc[:, grp_col].astype(str).str.strip() == 'Residual')[0])
    resid_var_fig1c = float(pd.to_numeric(s11.iloc[res_row, var_col], errors='coerce'))
    # Rescale residual variance to deduplicated mutation count
    resid_var_dedup = resid_var_fig1c * (dedup_scale ** 2)
    r_cov_adj = float((mean_all_per_swab ** 2) / max(resid_var_dedup - mean_all_per_swab, 1.0))

    # (2) Unadjusted pooled zero-mutation swabs (13/707) and extreme bound if all 13 zeros came from 254mm2 swabs (13/242 at true mean m254)
    n_zero_swabs = 13
    obs_pos_swabs = (NS - n_zero_swabs) / NS
    r_pool = float(brentq(lambda r: (1.0 + mean_all_per_swab / r) ** (-r) - (n_zero_swabs / NS), 0.05, 50.0))
    r_254_true = float(brentq(lambda r: (1.0 + m254 / r) ** (-r) - (n_zero_swabs / n_254), 0.05, 50.0))
    print(f'Yokoyama NB dispersion r: covariate-adjusted LMM r={r_cov_adj:.2f}, unadjusted pooled r={r_pool:.2f}, extreme 254mm2-zero bound r={r_254_true:.2f}')

    # Demographic standardisation: evaluate Table S11 Fig. 3C germline low-risk models at TwinsUK-matched profile (68 yr, 3 alcohol u/wk, 5 pack-yr)
    low_models = {}
    cur_gene = None
    in_low_block = False
    for idx, row in s11.iterrows():
        panel_str = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ''
        data_str = str(row.iloc[2]).strip() if pd.notna(row.iloc[2]) else ''
        form_str = str(row.iloc[3]).strip() if pd.notna(row.iloc[3]) else ''
        var_str = str(row.iloc[4]).strip() if pd.notna(row.iloc[4]) else ''
        est_val = pd.to_numeric(row.iloc[5], errors='coerce')
        if panel_str == 'Fig.3C':
            in_low_block = True
        if in_low_block and 'germline high-risk' in data_str:
            break
        if in_low_block and '_number ~' in form_str and 'germline low-risk' in data_str:
            cur_gene = form_str.split('_number')[0].strip()
            low_models[cur_gene] = {}
        elif in_low_block and '_sumVAF ~' in form_str:
            cur_gene = None
        if in_low_block and cur_gene is not None and pd.notna(est_val) and var_str in ('(Intercept)', 'age', 'alcohol', 'tobacco'):
            low_models[cur_gene][var_str] = float(est_val)

    std_rows = []
    for g in ['NOTCH1', 'TP53', 'FAT1', 'NOTCH2', 'CHEK2', 'PPM1D', 'AJUBA', 'CUL3', 'ARID1A', 'ZNF750', 'ZFP36L2', 'CDKN2A']:
        if g in low_models and g in v.index:
            coefs = low_models[g]
            # Nonsynonymous fraction within gene in Yokoyama Table S7
            ns_frac = float(v.loc[g, 'n_nonsyn'] / max(v.loc[g, 'n_nonsyn'] + v.loc[g, 'n_syn'], 1.0))
            pred_all = max(0.0, coefs.get('(Intercept)', 0.0) + coefs.get('age', 0.0) * 68.0 + coefs.get('alcohol', 0.0) * 3.0 + coefs.get('tobacco', 0.0) * 5.0)
            pred_ns = pred_all * ns_frac
            law_ns = float(v.loc[g, 'lawson_ge0.16'])
            raw_ns = float(v.loc[g, 'per_swab'])
            std_rows.append(dict(
                Gene=g,
                yokoyama_raw_per_swab=raw_ns,
                yokoyama_std_twinsuk_profile=pred_ns,
                lawson_pred_ge0p16=law_ns,
                raw_ratio=raw_ns / law_ns if law_ns > 0 else np.nan,
                standardised_ratio=pred_ns / law_ns if law_ns > 0 else np.nan,
            ))
    std_df = pd.DataFrame(std_rows)
    std_df.to_csv('results/yokoyama_standardised.tsv', sep='\t', index=False)
    major6 = std_df[std_df.Gene.isin(['NOTCH1', 'TP53', 'FAT1', 'NOTCH2', 'CHEK2', 'PPM1D'])]
    std_major6_sum = float(major6['yokoyama_std_twinsuk_profile'].sum())
    law_major6_sum = float(major6['lawson_pred_ge0p16'].sum())
    raw_major6_sum = float(major6['yokoyama_raw_per_swab'].sum())
    std_ratio_major6 = std_major6_sum / law_major6_sum
    print('\n--- Demographic-standardised Japan vs UK comparison ---')
    print(std_df.round(4).to_string(index=False))
    print(f'Major-6 genes raw sum={raw_major6_sum:.2f}, TwinsUK-standardised sum={std_major6_sum:.2f} vs UK={law_major6_sum:.2f} -> standardised ratio={std_ratio_major6:.2f}x (down from {raw_major6_sum/law_major6_sum:.2f}x raw)')

    lam_uk_25 = float(v['lawson_ge0.16'].sum())
    pred_uk_pois_25 = float(1.0 - np.exp(-lam_uk_25))
    pred_uk_nb_hi_25 = float(1.0 - (1.0 + lam_uk_25 / r_cov_adj) ** (-r_cov_adj))
    pred_uk_nb_lo_25 = float(1.0 - (1.0 + lam_uk_25 / r_pool) ** (-r_pool))
    print(f'Yokoyama panel positivity >=0.16% VAF: observed 694/707 ({100*obs_pos_swabs:.1f}%), UK 25-gene lambda={lam_uk_25:.2f}, Poisson={100*pred_uk_pois_25:.1f}%, NB(r={r_cov_adj:.2f})={100*pred_uk_nb_hi_25:.1f}%, NB(r={r_pool:.2f})={100*pred_uk_nb_lo_25:.1f}%')

    with open('results/yokoyama_summary.json', 'w') as fh:
        json.dump({
            'n_swabs': NS,
            'n_positive_swabs': NS - n_zero_swabs,
            'obs_pos_rate': round(obs_pos_swabs, 6),
            'tot_dedup_mutations': int(tot_all_muts),
            'mean_all_per_swab': round(mean_all_per_swab, 6),
            'swab_mean_20mm2': round(float(m20), 4),
            'swab_mean_28mm2': round(float(m28), 4),
            'swab_mean_254mm2': round(float(m254), 4),
            'swab_ratio_254_vs_20': round(swab_ratio_254_to_20, 4),
            'nb_r_covariate_adj': round(r_cov_adj, 6),
            'nb_r_pooled_bound': round(r_pool, 6),
            'nb_r_254_zero_bound': round(r_254_true, 6),
            'std_major6_yokoyama': round(std_major6_sum, 4),
            'std_major6_uk': round(law_major6_sum, 4),
            'std_major6_ratio': round(std_ratio_major6, 4),
            'uk_25gene_lambda_0p16pct': round(lam_uk_25, 6),
            'uk_25gene_pred_poisson': round(pred_uk_pois_25, 6),
            'uk_25gene_pred_nb_hi': round(pred_uk_nb_hi_25, 6),
            'uk_25gene_pred_nb_lo': round(pred_uk_nb_lo_25, 6),
        }, fh, indent=2)

    v['yokoyama_std_twinsuk'] = std_df.set_index('Gene')['yokoyama_std_twinsuk_profile'].reindex(v.index)
    v.to_csv('results/yokoyama_gene_validation.tsv', sep='\t')


def compute_swab_fp_curves():
    pd.set_option('display.width', 250)
    rng = np.random.default_rng(1)
    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    T = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)

    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    TUt = list(tumour_units(M, oralT))
    TUm = list(tumour_units(M, oralM))
    G = GRID
    L = unit_lambda(n, grid=G)
    allu = sorted(set(u for us in TUt + TUm for u in us) | set(L.index))
    L = L.reindex(allu).fillna(0.0)
    mol = unit_molec(n, allu)

    B = 200
    Lb = [unit_lambda(n, units=allu, grid=G, boot=rng) for _ in range(B)]

    gene = lambda u: u.split(':')[0]
    tierA = sorted(T.index[T.tier == 'Tier A'])
    P = {
        'TP53 only': [u for u in allu if gene(u) == 'TP53'],
        'Naive core-7': [u for u in allu if gene(u) in ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8']],
        'Naive all reportable': allu,
        'Background-aware Tier A': tierA,
        'Tier A + TP53': tierA + ['TP53:trunc', 'TP53:mis'],
    }
    with open('results/panels.json', 'w') as fh:
        json.dump(P, fh, indent=2)

    # (1) FP vs LoD, swab (k=1) and pooled/rinse (k=5, 10, 20), with bootstrap CI & Negative Binomial dispersion bounds
    yok_meta = json.load(open('results/yokoyama_summary.json'))
    r_nb_hi = float(yok_meta['nb_r_covariate_adj'])
    r_nb_lo = float(yok_meta['nb_r_254_zero_bound'])

    rows = []
    used_units = sorted(set(sum(P.values(), [])))
    for k in (1, 5, 10, 20):
        Lk = dilute(L, k, grid=G, mol=mol)
        Lbk = [dilute(x.loc[used_units], k, grid=G, mol=mol) for x in Lb] if k != 1 else Lb
        for nm, us in P.items():
            for t in G:
                lam = float(Lk.loc[us, t].sum())
                bs = [float(x.reindex(us).fillna(0.0)[t].sum()) for x in Lbk]
                rows.append(dict(
                    specimen_k=k, panel=nm, LoD=t, lam=lam,
                    FP=1.0 - np.exp(-lam),
                    FP_lo=1.0 - np.exp(-np.percentile(bs, 2.5)),
                    FP_hi=1.0 - np.exp(-np.percentile(bs, 97.5)),
                    FP_NB_r1p84=1.0 - (1.0 + lam / r_nb_hi) ** (-r_nb_hi),
                    FP_NB_r0p86=1.0 - (1.0 + lam / r_nb_lo) ** (-r_nb_lo),
                    FP2hit=1.0 - np.exp(-lam) * (1.0 + lam),
                ))
    F = pd.DataFrame(rows)
    F.to_csv('results/swab_fp_vs_lod.tsv', sep='\t', index=False)
    for k in (1, 10):
        print(f'--- FP (95% CI) specimen k={k}')
        x = F[F.specimen_k == k].assign(v=lambda d: [f'{a:.3f} ({b:.3f}-{c:.3f})' for a, b, c in zip(d.FP, d.FP_lo, d.FP_hi)]).pivot(index='panel', columns='LoD', values='v')
        print(x.to_string())

    # (2) Single-molecule regime
    sm = []
    for nm, us in P.items():
        m = float(mol.reindex(us).sum())
        sm.append(dict(
            panel=nm,
            mutant_molecules_per_1000GE=1000.0 * m,
            **{f'P(>=1 mutant molecule | {D} GE)': 1.0 - np.exp(-D * m) for D in (300, 1000, 3000, 10000)},
        ))
    SM = pd.DataFrame(sm)
    SM.to_csv('results/single_molecule_fp.tsv', sep='\t', index=False)
    print(SM.round(3).to_string())

    # (3) Per-locus minimum mutant molecule calling (>=2 or >=3 duplex/UMI molecules without VAF floor) vs explicit VAF floor (k=1 swab)
    v_fine = np.geomspace(1e-5, 0.5, 400)
    L_swab_fine = dilute(L, 1, grid=list(v_fine), mol=mol)
    Lam_arr = L_swab_fine.to_numpy()
    dL = np.empty_like(Lam_arr)
    dL[:, :-1] = np.maximum(Lam_arr[:, :-1] - Lam_arr[:, 1:], 0.0)
    dL[:, -1] = np.maximum(Lam_arr[:, -1], 0.0)
    u_idx_map = {u: i for i, u in enumerate(L_swab_fine.index)}

    mf_rows = []
    for nm in ['Background-aware Tier A', 'TP53 only', 'Naive core-7']:
        idxs = [u_idx_map[u] for u in P[nm]]
        fp_vaf_02 = 1.0 - np.exp(-float(L.loc[P[nm], 0.002].sum()))
        for D_ge in (1000, 3000, 10000):
            dv = D_ge * v_fine
            p_call_2 = 1.0 - np.exp(-dv) * (1.0 + dv)
            p_call_3 = 1.0 - np.exp(-dv) * (1.0 + dv + 0.5 * (dv ** 2))
            lam_2 = float((dL[idxs] @ p_call_2).sum())
            lam_3 = float((dL[idxs] @ p_call_3).sum())
            mf_rows.append(dict(
                panel=nm,
                input_GE=D_ge,
                implied_min_VAF_2mol=2.0 / D_ge,
                FP_ge2_molecules_no_VAF_floor=1.0 - np.exp(-lam_2),
                FP_ge3_molecules_no_VAF_floor=1.0 - np.exp(-lam_3),
                FP_explicit_0p2pct_VAF_floor=fp_vaf_02,
            ))
    MF = pd.DataFrame(mf_rows)
    MF.to_csv('results/molecule_floor_vs_vaf.tsv', sep='\t', index=False)
    print('\n--- Per-locus mutant molecule floor vs explicit 0.2% VAF floor (swab k=1) ---')
    print(MF.round(4).to_string(index=False))


def main():
    estimate_background_tables()
    assign_marker_tiers()
    validate_japanese_cohort()
    compute_swab_fp_curves()


if __name__ == '__main__':
    main()
