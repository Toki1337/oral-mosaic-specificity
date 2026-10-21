# Normal oral epithelial background clone-rate tables and likelihood-ratio marker tiering
import os
import sys
sys.path.insert(0, 'scripts/lib')
import numpy as np
import pandas as pd
from core import (
    lam_table,
    DX_TOTAL_ORAL,
    N_ORAL,
    gene_or_prom_dx,
    platform_unit_prevalence,
    tumour_hit_counts,
    tumour_units,
    unit_lambda,
    unit_molec,
)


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


def main():
    estimate_background_tables()
    assign_marker_tiers()


if __name__ == '__main__':
    main()
