# Normal-epithelium vs OSCC selection (dNdScv), ClinVar TP53 site selection, trinucleotide context, and continuous Bayesian LLR
import sys
sys.path.insert(0, 'scripts/lib')
import json
import numpy as np
import pandas as pd
from scipy import stats
from core import (
    DX_TOTAL_ORAL,
    GRID,
    N_ORAL,
    Signal,
    dilute,
    evaluate,
    gene_or_prom_dx,
    optimise,
    platform_unit_prevalence,
    tumour_units,
    unit_lambda,
    unit_molec,
)
from llr import (
    build_context_bf as _shared_ctx_bf,
    build_llr_vaf_grid,
    build_tri_resolver,
    extract_normal_tri_probs,
    mut_motif_group,
    simulate_null_llr,
)


def run_selection_and_bayesian_llr():
    pd.set_option('display.width', 250)

    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    unit_lr_df = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)

    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oral_all = sorted(set(oralM) | set(oralT))

    # ---------- Normal-epithelium vs OSCC selection comparison (MOESM5 dNdScv + MOESM6 sitednds) ----------
    m5 = pd.read_excel('data/lawson/sp/MOESM5.xlsx', sheet_name='dNdScv_output_oral_epithelium')
    m5['gene_clean'] = m5['gene_name'].replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
    m5 = m5[m5['gene_clean'] != 'CDKN2A_ARF'].set_index('gene_clean')

    m6 = pd.read_excel('data/lawson/sp/MOESM6.xlsx', sheet_name='sitednds_oral')
    m6['gene_clean'] = m6['gene'].replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
    sig_sites_per_gene = m6[m6['qval'] < 0.05].groupby('gene_clean').size().to_dict()

    sel_rows = []
    for unit, row in unit_lr_df.iterrows():
        if row['prev'] <= 0 and row['molec_per_1000GE'] < 0.2:
            continue
        g, cls = unit.split(':', 1)
        if cls != 'promoter' and g in m5.index:
            dnds_row = m5.loc[g]
            w_mis = float(dnds_row['wmis_cv'])
            w_non = float(dnds_row['wnon_cv'])
            w_spl = float(dnds_row['wspl_cv'])
            w_ind = float(dnds_row['wind_cv'])
            q_pos = float(dnds_row['qglobalpos_cv'])
            w_unit = max(w_non, w_spl, w_ind) if cls == 'trunc' else w_mis
        else:
            w_mis = w_non = w_spl = w_ind = w_unit = np.nan
            q_pos = np.nan
        sel_rows.append(dict(
            unit=unit,
            gene=g,
            var_class=cls,
            tier=row['tier'],
            oscc_prev=float(row['prev']),
            normal_molec_per_1000GE=float(row['molec_per_1000GE']),
            LR_single_mol_1000GE=float(row['LR_single_mol_1000GE']),
            LR_at_0p2pct=float(row['LR@0.2%']),
            dnds_normal_wmis=w_mis,
            dnds_normal_wnon=w_non,
            dnds_normal_wspl=w_spl,
            dnds_normal_wind=w_ind,
            dnds_normal_unit=w_unit,
            dnds_normal_qglobalpos=q_pos,
            n_selected_sites_normal=int(sig_sites_per_gene.get(g, 0)),
            selection_ratio_log10=float(np.log10((row['prev'] + 0.002) / max(w_unit, 0.1))) if pd.notna(w_unit) else np.nan,
        ))

    sel_df = pd.DataFrame(sel_rows).sort_values('LR_single_mol_1000GE', ascending=False)
    sel_df.to_csv('results/normal_vs_oscc_selection.tsv', sep='\t', index=False)

    sel_valid = sel_df.dropna(subset=['dnds_normal_unit'])
    w_tierA = sel_valid[sel_valid.tier == 'Tier A']['dnds_normal_unit']
    w_tierC = sel_valid[(sel_valid.tier == 'Tier C') & (sel_valid.normal_molec_per_1000GE >= 1.0)]['dnds_normal_unit']
    mw_p = float(stats.mannwhitneyu(w_tierA, w_tierC, alternative='two-sided').pvalue)
    spear_w_bg = stats.spearmanr(sel_valid['dnds_normal_unit'], sel_valid['normal_molec_per_1000GE'])
    print('--- Normal-epithelium vs OSCC selection ---')
    print(f'Tier A coding (n={len(w_tierA)}) median normal dN/dS = {w_tierA.median():.2f} (IQR {w_tierA.quantile(0.25):.2f}-{w_tierA.quantile(0.75):.2f}) vs major Tier C (n={len(w_tierC)}) median = {w_tierC.median():.2f} (Mann-Whitney P = {mw_p:.4g})')
    print(f'Spearman(normal unit dN/dS, normal molec/1000GE) across {len(sel_valid)} active coding units: rho = {spear_w_bg.statistic:.3f}, P = {spear_w_bg.pvalue:.3g}')

    # ---------- ClinVar pathogenic variant selection in normal oral epithelium (MOESM6 clinvar_annotation) ----------
    cv = pd.read_excel('data/lawson/sp/MOESM6.xlsx', sheet_name='clinvar_annotation', header=1)
    cv = cv[cv['chr'].notna() & cv['pos'].notna()].copy()
    cv['chr_s'] = cv['chr'].map(lambda x: str(int(x)) if isinstance(x, (int, float)) else str(x))
    cv['pos_s'] = cv['pos'].astype(int).astype(str)
    cv['site_key'] = cv['chr_s'] + ':' + cv['pos_s'] + ':' + cv['ref'].astype(str) + '>' + cv['mut'].astype(str)

    n_site = n.copy()
    n_site['site_key'] = n_site['chr'].astype(str) + ':' + n_site['pos'].astype(str) + ':' + n_site['ref'].astype(str) + '>' + n_site['mut'].astype(str)
    dx_map_cv = gene_or_prom_dx(n)

    tp_path_w = pd.to_numeric(cv[(cv['gene'] == 'TP53') & (cv['clinvar'] == 'Pathogenic')]['w'], errors='coerce').dropna()
    tp_vus_w = pd.to_numeric(cv[(cv['gene'] == 'TP53') & (cv['clinvar'] == 'Uncertain_significance')]['w'], errors='coerce').dropna()
    mw_clinvar_p = float(stats.mannwhitneyu(tp_path_w, tp_vus_w, alternative='two-sided').pvalue)

    clinvar_rows = []
    for lbl_cv, sub_cv in [
        ('All ClinVar Pathogenic sites (TP53/NOTCH1/PPM1D)', cv[cv['clinvar'] == 'Pathogenic']),
        ('TP53 ClinVar Pathogenic sites only', cv[(cv['gene'] == 'TP53') & (cv['clinvar'] == 'Pathogenic')]),
        ('TP53 ClinVar Uncertain_significance (VUS) sites', cv[(cv['gene'] == 'TP53') & (cv['clinvar'] == 'Uncertain_significance')]),
        ('NOTCH1 ClinVar Pathogenic sites', cv[(cv['gene'] == 'NOTCH1') & (cv['clinvar'] == 'Pathogenic')]),
        ('PPM1D ClinVar Pathogenic sites', cv[(cv['gene'] == 'PPM1D') & (cv['clinvar'] == 'Pathogenic')]),
    ]:
        if len(sub_cv) == 0:
            continue
        s_keys = set(sub_cv['site_key'])
        n_m = n_site[n_site['site_key'].isin(s_keys)].copy()
        n_calls = int(len(n_m))
        n_mol = int(n_m['times_called'].sum())
        # Locus-adjusted mutant molecules per GE across matched genes
        mu_tot = 0.0
        for g_cv, g_df in n_m.groupby('gene'):
            mu_tot += float(g_df['times_called'].sum()) / float(dx_map_cv.get(g_cv, DX_TOTAL_ORAL))
        if len(n_m):
            n_m['unit'] = 'CV_SET'
            n_m['reportable'] = True
            L_cv = unit_lambda(n_m, units=['CV_SET'], grid=GRID)
            fp_01 = float(1.0 - np.exp(-float(L_cv.loc['CV_SET', 0.001])))
            fp_02 = float(1.0 - np.exp(-float(L_cv.loc['CV_SET', 0.002])))
            fp_05 = float(1.0 - np.exp(-float(L_cv.loc['CV_SET', 0.005])))
        else:
            fp_01 = fp_02 = fp_05 = 0.0
        w_vals = pd.to_numeric(sub_cv['w'], errors='coerce').dropna()
        clinvar_rows.append(dict(
            clinvar_stratum=lbl_cv,
            n_sites=int(len(sub_cv)),
            normal_donor_calls=n_calls,
            normal_duplex_molecules=n_mol,
            mutant_molecules_per_1000GE=1000.0 * mu_tot,
            single_mol_FP_1000GE=1.0 - np.exp(-1000.0 * mu_tot),
            single_mol_FP_3000GE=1.0 - np.exp(-3000.0 * mu_tot),
            swab_FP_0p1pct_LoD=fp_01,
            swab_FP_0p2pct_LoD=fp_02,
            swab_FP_0p5pct_LoD=fp_05,
            site_dnds_w_median=float(w_vals.median()) if len(w_vals) else np.nan,
            site_dnds_w_IQR_lo=float(w_vals.quantile(0.25)) if len(w_vals) else np.nan,
            site_dnds_w_IQR_hi=float(w_vals.quantile(0.75)) if len(w_vals) else np.nan,
            mannwhitney_p_vs_TP53_VUS=mw_clinvar_p if lbl_cv == 'TP53 ClinVar Pathogenic sites only' else np.nan,
        ))
    clinvar_df = pd.DataFrame(clinvar_rows)
    clinvar_df.to_csv('results/clinvar_tp53_selection.tsv', sep='\t', index=False)
    print('\n--- ClinVar pathogenic variant selection ---')
    print(clinvar_df.round(4).to_string(index=False))

    # ---------- 96-channel trinucleotide mutational context (APOBEC vs aging CpG) ----------

    tx = json.load(open('data/lawson/tx.json'))
    resolve_cancer_tri, _ = build_tri_resolver(tx, n)


    ACGT = {'A', 'C', 'G', 'T'}
    Mo_snv = M[M.sid.isin(oral_all) & M.nonsyn & M.ref.isin(ACGT) & M.alt.isin(ACGT)].copy()
    Mo_snv['tri'] = [resolve_cancer_tri(r) for _, r in Mo_snv.iterrows()]
    Mo_snv['motif_group'] = Mo_snv['tri'].map(mut_motif_group)

    n_snv = n[n.nonsyn & (n.type == 'snv')].copy()
    n_snv['motif_group'] = n_snv['tri'].map(mut_motif_group)

    # 96-channel table across reportable SNVs
    n_rep_snv = n_snv[n_snv.reportable]
    m_rep_snv = Mo_snv[Mo_snv.reportable]
    all_96 = sorted(set(n_rep_snv['tri'].dropna()) | set(m_rep_snv['tri'].dropna()))
    all_96 = [c for c in all_96 if len(c) == 5 and '>' in c]

    nc_cnt = n_rep_snv['tri'].value_counts()
    mc_cnt = m_rep_snv['tri'].value_counts()
    tot_nc = float(len(n_rep_snv))
    tot_mc = float(len(m_rep_snv))
    alpha_ctx = 2.0  # empirical Bayes Dirichlet smoothing

    tri_rows = []
    for ch in all_96:
        cn = int(nc_cnt.get(ch, 0))
        cm = int(mc_cnt.get(ch, 0))
        fn = (cn + alpha_ctx) / (tot_nc + alpha_ctx * len(all_96))
        fm = (cm + alpha_ctx) / (tot_mc + alpha_ctx * len(all_96))
        bf = fm / fn
        tri_rows.append(dict(
            channel_96=ch,
            motif_group=mut_motif_group(ch),
            normal_reportable_SNVs=cn,
            normal_freq=cn / tot_nc,
            oscc_reportable_SNVs=cm,
            oscc_freq=cm / tot_mc,
            context_LR_oscc_vs_normal=bf,
        ))
    tri_df = pd.DataFrame(tri_rows).sort_values('context_LR_oscc_vs_normal', ascending=False)
    tri_df.to_csv('results/trinucleotide_context.tsv', sep='\t', index=False)

    # Motif-group enrichment summary (all nonsyn SNVs, reportable SNVs, PIK3CA, TP53, NOTCH1)
    ctx_sum_rows = []
    for scope_nm, df_n, df_m in [
        ('All nonsynonymous SNVs', n_snv, Mo_snv),
        ('All reportable SNVs', n_rep_snv, m_rep_snv),
        ('PIK3CA reportable SNVs', n_rep_snv[n_rep_snv.gene == 'PIK3CA'], m_rep_snv[m_rep_snv.gene == 'PIK3CA']),
        ('TP53 reportable SNVs', n_rep_snv[n_rep_snv.gene == 'TP53'], m_rep_snv[m_rep_snv.gene == 'TP53']),
        ('NOTCH1 reportable SNVs', n_rep_snv[n_rep_snv.gene == 'NOTCH1'], m_rep_snv[m_rep_snv.gene == 'NOTCH1']),
    ]:
        for grp in ['APOBEC (TCW>T/G)', 'Aging CpG>TpG (NCG>T)', 'C>A transversion', 'Other SNV']:
            a = int((df_m['motif_group'] == grp).sum())
            b = int(len(df_m) - a)
            c = int((df_n['motif_group'] == grp).sum())
            d_cnt = int(len(df_n) - c)
            odds_r, fp_val = stats.fisher_exact([[a, b], [c, d_cnt]])
            ctx_sum_rows.append(dict(
                scope=scope_nm,
                motif_group=grp,
                oscc_count=a,
                oscc_total=len(df_m),
                oscc_pct=a / max(len(df_m), 1),
                normal_count=c,
                normal_total=len(df_n),
                normal_pct=c / max(len(df_n), 1),
                fold_enrichment=(a / max(len(df_m), 1)) / max(c / max(len(df_n), 1), 1e-9),
                odds_ratio=float(odds_r),
                fisher_p=float(fp_val),
            ))
    ctx_sum_df = pd.DataFrame(ctx_sum_rows)
    ctx_sum_df.to_csv('results/context_motif_summary.tsv', sep='\t', index=False)
    print('\n--- Mutational context enrichment ---')
    print(ctx_sum_df[ctx_sum_df.motif_group.isin(['APOBEC (TCW>T/G)', 'Aging CpG>TpG (NCG>T)'])].round(4).to_string(index=False))

    # ------------------------------------------------------------
    # Continuous Bayesian composite log-likelihood-ratio (LLR) classifier
    #    Composite log-likelihood ratio under independent Poisson background:
    #    T_LLR = sum_i ln( 1 + [ p_{u_i} * f(v_i) / b_{u_i,k}(v_i) ] * BF_ctx(kappa_i | g_i) )
    # ------------------------------------------------------------
    allu = sorted(unit_lr_df.index)
    u_to_idx = {u: i for i, u in enumerate(allu)}
    prev_df, msk468_genes = platform_unit_prevalence(M, S, allu)

    lod = 0.0002
    k_rinse = 30
    L_base = unit_lambda(n, units=allu, grid=GRID)
    mol_base = unit_molec(n, allu)
    v_grid, L_fine, d_lam_sm, d_lam_true, p_tum_bin = build_llr_vaf_grid(
        L_base, mol_base, k_eff=k_rinse, lod=lod, n_oral=N_ORAL,
    )
    n_rep_all, normal_tri_probs_by_u = extract_normal_tri_probs(n)

    M_rep_all = M[M.sid.isin(oral_all) & M.reportable].copy()
    M_rep_all['tri_key'] = [resolve_cancer_tri(r) for _, r in M_rep_all.iterrows()]


    def build_context_bf(train_sids, prior_w=8.0, clip_bounds=(0.70, 2.34)):
        return _shared_ctx_bf(M_rep_all[M_rep_all.sid.isin(train_sids)], n_rep_all, prior_w=prior_w, clip_bounds=clip_bounds)


    def simulate_null_scores(ratio_ub, d_lam_mat, ctx_bf, rng, n_mc=200000, use_ctx=True, agg_mode='sum'):
        return simulate_null_llr(
            allu, ratio_ub, d_lam_mat, v_grid, normal_tri_probs_by_u, ctx_bf, rng,
            n_mc=n_mc, use_ctx=use_ctx, agg_mode=agg_mode,
        )


    def eval_cancer_scores(sids, ratio_ub, ctx_bf, sig_obj, use_ctx=True, noisy_umi=False, rng=None, agg_mode='sum'):
        """Evaluate tumour-driven T_LLR score distribution via numerical integration over a 1,601-point standard-normal grid (or 800-draw finite-UMI Monte Carlo)."""
        sub_m = M_rep_all[M_rep_all.sid.isin(sids)]
        pt_calls = {}
        for sid, g_df in sub_m.groupby('sid'):
            u_best = {}
            for _, r in g_df.iterrows():
                u = r['unit']
                bf_val = ctx_bf.get((r['gene'], mut_motif_group(r['tri_key'])), 1.0) if use_ctx else 1.0
                if u not in u_best or bf_val > u_best[u]:
                    u_best[u] = bf_val
            pt_calls[sid] = list(u_best.items())

        if not noisy_umi:
            z_grid = np.linspace(-4.5, 4.5, 1601)
            dz = z_grid[1] - z_grid[0]
            pz = stats.norm.pdf(z_grid) * dz
            f_vals = np.exp(sig_obj.mu + sig_obj.s * z_grid)
            b_idx = np.clip(np.searchsorted(v_grid, f_vals, side='right') - 1, 0, len(v_grid) - 1)
            valid_f = f_vals >= lod
            pt_score_mats = []
            for sid in sids:
                calls = pt_calls.get(sid, [])
                sc = np.zeros_like(z_grid)
                if calls:
                    for u, bf_val in calls:
                        if u in u_to_idx and ratio_ub[u_to_idx[u]].max() > 0:
                            contrib = np.log1p(ratio_ub[u_to_idx[u], b_idx[valid_f]] * bf_val)
                            if agg_mode == 'max':
                                sc[valid_f] = np.maximum(sc[valid_f], contrib)
                            else:
                                sc[valid_f] += contrib
                pt_score_mats.append(sc)
            return np.array(pt_score_mats), pz
        else:
            # Finite UMI depth (5,000 GE, >=2 molecules) + lognormal intratumoural subclonal jitter exp(0.35 * N(0,1)) across 800 draws
            n_draws = 800
            D_ge = 5000.0
            pz = np.full(n_draws, 1.0 / n_draws)
            pt_score_mats = []
            for sid in sids:
                calls = pt_calls.get(sid, [])
                if not calls:
                    pt_score_mats.append(np.zeros(n_draws))
                    continue
                f_base = np.exp(sig_obj.mu + sig_obj.s * rng.standard_normal(n_draws))
                sc = np.zeros(n_draws)
                for u, bf_val in calls:
                    if u in u_to_idx and ratio_ub[u_to_idx[u]].max() > 0:
                        f_var = f_base * np.exp(0.35 * rng.standard_normal(n_draws))
                        mol_cnt = rng.poisson(np.clip(D_ge * f_var, 0.0, 5000.0))
                        v_obs = mol_cnt / D_ge
                        valid = (v_obs >= lod) & (mol_cnt >= 2)
                        if valid.any():
                            bi = np.clip(np.searchsorted(v_grid, v_obs[valid], side='right') - 1, 0, len(v_grid) - 1)
                            sc[valid] += np.log1p(ratio_ub[u_to_idx[u], bi] * bf_val)
                pt_score_mats.append(sc)
            return np.array(pt_score_mats), pz


    rng_main = np.random.default_rng(2026)

    p_M = np.maximum(prev_df['prev_MSK'].fillna(0.0).to_numpy(), 0.002)
    cand_M_mask = prev_df['prev_MSK'].fillna(0.0).to_numpy() >= 0.015
    ratio_M = np.where(cand_M_mask[:, None], (p_M[:, None] * p_tum_bin[None, :]) / d_lam_sm, 0.0)
    ctx_M = build_context_bf(set(oralM))

    p_T = np.maximum(prev_df['prev_TCGA'].fillna(0.0).to_numpy(), 0.002)
    cand_T_mask = np.array([(prev_df.loc[u, 'prev_TCGA'] >= 0.015) and (u.split(':')[0] in msk468_genes) for u in allu])
    ratio_T = np.where(cand_T_mask[:, None], (p_T[:, None] * p_tum_bin[None, :]) / d_lam_sm, 0.0)
    ctx_T = build_context_bf(set(oralT))

    null_train_M = simulate_null_scores(ratio_M, d_lam_sm, ctx_M, rng_main, n_mc=200000, use_ctx=True)
    null_true_M = simulate_null_scores(ratio_M, d_lam_true, ctx_M, rng_main, n_mc=200000, use_ctx=True)
    null_train_M_noctx = simulate_null_scores(ratio_M, d_lam_sm, ctx_M, rng_main, n_mc=200000, use_ctx=False)
    null_true_M_noctx = simulate_null_scores(ratio_M, d_lam_true, ctx_M, rng_main, n_mc=200000, use_ctx=False)

    null_train_T = simulate_null_scores(ratio_T, d_lam_sm, ctx_T, rng_main, n_mc=200000, use_ctx=True)
    null_true_T = simulate_null_scores(ratio_T, d_lam_true, ctx_T, rng_main, n_mc=200000, use_ctx=True)

    null_sorted_M = np.sort(null_true_M)
    null_sorted_M_nc = np.sort(null_true_M_noctx)
    null_sorted_T = np.sort(null_true_T)

    sig_std = Signal(0.0065, 1.90)
    sig_early = Signal(0.0030, 1.90)

    sc_M_on_M, pz_std = eval_cancer_scores(oralM, ratio_M, ctx_M, sig_std, use_ctx=True)
    sc_M_on_T, _ = eval_cancer_scores(oralT, ratio_M, ctx_M, sig_std, use_ctx=True)
    sc_M_on_M_noctx, _ = eval_cancer_scores(oralM, ratio_M, ctx_M, sig_std, use_ctx=False)
    sc_M_on_T_noctx, _ = eval_cancer_scores(oralT, ratio_M, ctx_M, sig_std, use_ctx=False)
    sc_M_on_M_early, _ = eval_cancer_scores(oralM, ratio_M, ctx_M, sig_early, use_ctx=True)
    sc_M_on_T_early, _ = eval_cancer_scores(oralT, ratio_M, ctx_M, sig_early, use_ctx=True)
    sc_M_on_M_umi, pz_umi = eval_cancer_scores(oralM, ratio_M, ctx_M, sig_std, use_ctx=True, noisy_umi=True, rng=rng_main)
    sc_M_on_T_umi, _ = eval_cancer_scores(oralT, ratio_M, ctx_M, sig_std, use_ctx=True, noisy_umi=True, rng=rng_main)

    sc_T_on_T, _ = eval_cancer_scores(oralT, ratio_T, ctx_T, sig_std, use_ctx=True)
    sc_T_on_M, _ = eval_cancer_scores(oralM, ratio_T, ctx_T, sig_std, use_ctx=True)


    def sens_at_thr(sc_mat, pz_w, thr):
        return float(((sc_mat > thr) @ pz_w).mean())


    def convolved_pos_at_thr(sc_mat, pz_w, null_sorted_arr, thr):
        """Background-convolved cancer positivity P(T_tum + T_bg > thr) convolving independent normal background clones."""
        p_exceed = 1.0 - np.searchsorted(null_sorted_arr, thr - sc_mat, side='right') / len(null_sorted_arr)
        return float(((p_exceed) @ pz_w).mean())


    # Build full ROC curve (calibrated via training-null thresholds including FP <= 1% and FP <= 5% operating points)
    q_budgets = np.unique(np.concatenate([np.linspace(0.0005, 0.055, 65), np.linspace(0.06, 0.995, 45), [0.01, 0.05]]))
    thr_sweep = [float(np.quantile(null_train_M, 1.0 - qb)) for qb in q_budgets] + [-1.0]
    roc_rows = []
    for thr in thr_sweep:
        fp_emp = float((null_true_M > thr).mean()) if thr >= 0 else 1.0
        s_m = sens_at_thr(sc_M_on_M, pz_std, thr) if thr >= 0 else 1.0
        s_t = sens_at_thr(sc_M_on_T, pz_std, thr) if thr >= 0 else 1.0
        roc_rows.append(dict(
            method='Bayesian composite LLR (trained MSK)',
            FP=fp_emp, sens_MSK=s_m, sens_TCGA=s_t,
            youdenJ_MSK=s_m * (1 - fp_emp), youdenJ_TCGA=s_t * (1 - fp_emp),
        ))

    # Continuous threshold sweep for Fixed Tier A, Naive core-7, and discrete greedy VAF gating
    RG_dense = list(np.geomspace(0.0001, 0.05, 50))
    L_r_dense = dilute(L_base, k_rinse, grid=RG_dense, mol=mol_base)
    TUm = list(tumour_units(M, oralM))
    TUt = list(tumour_units(M, oralT))
    tierA_u = sorted(unit_lr_df.index[unit_lr_df.tier == 'Tier A'])
    core7_u = [u for u in allu if u.split(':')[0] in ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8']]

    for m_name, u_list in [('Background-aware Tier A (uniform gate)', tierA_u), ('Naive core-7 (uniform gate)', core7_u)]:
        for tv in RG_dense:
            tau_u = {u: tv for u in u_list}
            s_m, fp_v, _, _, yj_m = evaluate(tau_u, L_r_dense, TUm, sig_std)
            s_t, _, _, _, yj_t = evaluate(tau_u, L_r_dense, TUt, sig_std)
            roc_rows.append(dict(method=m_name, FP=fp_v, sens_MSK=s_m, sens_TCGA=s_t, youdenJ_MSK=yj_m, youdenJ_TCGA=yj_t))

    RG_std = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    L_r_std = dilute(L_base, k_rinse, grid=RG_std, mol=mol_base)
    L_r_std_opt = L_r_std + 0.5 / N_ORAL
    cand_M_std = [u for u in allu if prev_df.loc[u, 'prev_MSK'] >= 0.02]
    for fp_b in [0.003, 0.005, 0.008, 0.01, 0.012, 0.014, 0.016, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]:
        tau_g = optimise(L_r_std_opt.loc[cand_M_std], TUm, sig_std, lod, fp_b, grid=RG_std)
        s_m, fp_v, _, _, yj_m = evaluate(tau_g, L_r_std, TUm, sig_std)
        s_t, _, _, _, yj_t = evaluate(tau_g, L_r_std, TUt, sig_std)
        roc_rows.append(dict(method='Discrete greedy VAF gating (trained MSK)', FP=fp_v, sens_MSK=s_m, sens_TCGA=s_t, youdenJ_MSK=yj_m, youdenJ_TCGA=yj_t))

    llr_roc = pd.DataFrame(roc_rows).sort_values(['method', 'FP'])
    llr_roc.to_csv('results/bayesian_llr_roc.tsv', sep='\t', index=False)


    def calc_pauc_05(df_m, col_s):
        d = df_m.sort_values('FP')
        xs = np.concatenate([[0.0], d['FP'].to_numpy(), [1.0]])
        ys = np.concatenate([[0.0], d[col_s].to_numpy(), [1.0]])
        ys = np.maximum.accumulate(ys)
        grid_x = np.linspace(0.0, 0.05, 500)
        grid_y = np.interp(grid_x, xs, ys)
        return float(np.trapezoid(grid_y, grid_x) / 0.05)


    pauc_bayes_M = calc_pauc_05(llr_roc[llr_roc.method == 'Bayesian composite LLR (trained MSK)'], 'sens_MSK')
    pauc_bayes_T = calc_pauc_05(llr_roc[llr_roc.method == 'Bayesian composite LLR (trained MSK)'], 'sens_TCGA')
    pauc_greedy_M = calc_pauc_05(llr_roc[llr_roc.method == 'Discrete greedy VAF gating (trained MSK)'], 'sens_MSK')
    pauc_greedy_T = calc_pauc_05(llr_roc[llr_roc.method == 'Discrete greedy VAF gating (trained MSK)'], 'sens_TCGA')
    pauc_tierA_M = calc_pauc_05(llr_roc[llr_roc.method == 'Background-aware Tier A (uniform gate)'], 'sens_MSK')
    pauc_tierA_T = calc_pauc_05(llr_roc[llr_roc.method == 'Background-aware Tier A (uniform gate)'], 'sens_TCGA')
    pauc_core7_M = calc_pauc_05(llr_roc[llr_roc.method == 'Naive core-7 (uniform gate)'], 'sens_MSK')
    pauc_core7_T = calc_pauc_05(llr_roc[llr_roc.method == 'Naive core-7 (uniform gate)'], 'sens_TCGA')

    # Multimodal arm-level lcWGS CNA parameters (Poell et al. 2023; Muijlwijk et al. 2024)
    cna_prevalence = 0.78
    cna_lod = 0.005  # tumour DNA fraction TF = 2 * f >= 0.5% (heterozygous VAF f >= 0.25%)
    cna_fp = 0.005

    tau_disc1 = optimise(L_r_std_opt.loc[cand_M_std], TUm, sig_std, lod, 0.01, grid=RG_std)
    tau_disc5 = optimise(L_r_std_opt.loc[cand_M_std], TUm, sig_std, lod, 0.05, grid=RG_std)
    _, fp_disc1, _, _, _ = evaluate(tau_disc1, L_r_std, TUm, sig_std)


    def per_patient_disc_sens(tu_list, tau_dict, sig_obj):
        out = np.zeros(len(tu_list), dtype=float)
        for idx_p, us in enumerate(tu_list):
            ts = [tau_dict[u] for u in us if u in tau_dict and np.isfinite(tau_dict[u])]
            if ts:
                out[idx_p] = float(sig_obj.S(min(ts)))
        return out


    rng_boot = np.random.default_rng(42)


    def paired_holdout_stats(b_vec, d_vec):
        diff = b_vec - d_vec
        idx_b = rng_boot.integers(0, len(diff), size=(10000, len(diff)))
        boot_m = diff[idx_b].mean(axis=1)
        lo, hi = np.quantile(boot_m, [0.025, 0.975])
        if np.allclose(diff, 0.0):
            pv = 1.0
        else:
            pv = float(stats.wilcoxon(b_vec, d_vec, zero_method='wilcox', alternative='two-sided').pvalue)
        return float(diff.mean()), float(lo), float(hi), pv


    p_disc1_T = per_patient_disc_sens(TUt, tau_disc1, sig_std)
    p_disc5_T = per_patient_disc_sens(TUt, tau_disc5, sig_std)
    p_disc5_T_early = per_patient_disc_sens(TUt, tau_disc5, sig_early)

    sum_rows = []
    for budget_lbl, fp_b, d_vec_T in [('FP <= 1%', 0.01, p_disc1_T), ('FP <= 5%', 0.05, p_disc5_T)]:
        thr_m = float(np.quantile(null_train_M, 1.0 - fp_b))
        fp_m = float((null_true_M > thr_m).mean())
        s_mm = sens_at_thr(sc_M_on_M, pz_std, thr_m)
        s_mt = sens_at_thr(sc_M_on_T, pz_std, thr_m)
        pc_mm = convolved_pos_at_thr(sc_M_on_M, pz_std, null_sorted_M, thr_m)
        pc_mt = convolved_pos_at_thr(sc_M_on_T, pz_std, null_sorted_M, thr_m)
        b_vec_T = (sc_M_on_T > thr_m).astype(float) @ pz_std
        dg_m, dg_lo, dg_hi, dg_p = paired_holdout_stats(b_vec_T, d_vec_T)
        sum_rows.append(dict(
            model=f'Bayesian composite LLR (VAF + context; {budget_lbl}, trained MSK)',
            FP=fp_m, sens_MSK=s_mm, youdenJ_MSK=s_mm * (1 - fp_m),
            sens_TCGA=s_mt, youdenJ_TCGA=s_mt * (1 - fp_m),
            pos_cancer_convolved_MSK=pc_mm, youdenJ_convolved_MSK=pc_mm - fp_m,
            pos_cancer_convolved_TCGA=pc_mt, youdenJ_convolved_TCGA=pc_mt - fp_m,
            pAUC5_MSK=pauc_bayes_M, pAUC5_TCGA=pauc_bayes_T,
            paired_gain_vs_discrete_TCGA=dg_m, paired_gain_95CI_lo_TCGA=dg_lo,
            paired_gain_95CI_hi_TCGA=dg_hi, paired_wilcoxon_P_TCGA=dg_p,
        ))

        thr_m_nc = float(np.quantile(null_train_M_noctx, 1.0 - fp_b))
        fp_m_nc = float((null_true_M_noctx > thr_m_nc).mean())
        s_mm_nc = sens_at_thr(sc_M_on_M_noctx, pz_std, thr_m_nc)
        s_mt_nc = sens_at_thr(sc_M_on_T_noctx, pz_std, thr_m_nc)
        pc_mm_nc = convolved_pos_at_thr(sc_M_on_M_noctx, pz_std, null_sorted_M_nc, thr_m_nc)
        pc_mt_nc = convolved_pos_at_thr(sc_M_on_T_noctx, pz_std, null_sorted_M_nc, thr_m_nc)
        b_vec_nc = (sc_M_on_T_noctx > thr_m_nc).astype(float) @ pz_std
        dg_nc, lo_nc, hi_nc, p_nc = paired_holdout_stats(b_vec_nc, d_vec_T)
        sum_rows.append(dict(
            model=f'Bayesian continuous VAF LLR (no context; {budget_lbl}, trained MSK)',
            FP=fp_m_nc, sens_MSK=s_mm_nc, youdenJ_MSK=s_mm_nc * (1 - fp_m_nc),
            sens_TCGA=s_mt_nc, youdenJ_TCGA=s_mt_nc * (1 - fp_m_nc),
            pos_cancer_convolved_MSK=pc_mm_nc, youdenJ_convolved_MSK=pc_mm_nc - fp_m_nc,
            pos_cancer_convolved_TCGA=pc_mt_nc, youdenJ_convolved_TCGA=pc_mt_nc - fp_m_nc,
            pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
            paired_gain_vs_discrete_TCGA=dg_nc, paired_gain_95CI_lo_TCGA=lo_nc,
            paired_gain_95CI_hi_TCGA=hi_nc, paired_wilcoxon_P_TCGA=p_nc,
        ))

        thr_t = float(np.quantile(null_train_T, 1.0 - fp_b))
        fp_t = float((null_true_T > thr_t).mean())
        s_tm = sens_at_thr(sc_T_on_M, pz_std, thr_t)
        s_tt = sens_at_thr(sc_T_on_T, pz_std, thr_t)
        pc_tm = convolved_pos_at_thr(sc_T_on_M, pz_std, null_sorted_T, thr_t)
        pc_tt = convolved_pos_at_thr(sc_T_on_T, pz_std, null_sorted_T, thr_t)
        sum_rows.append(dict(
            model=f'Bayesian composite LLR (VAF + context; {budget_lbl}, trained TCGA)',
            FP=fp_t, sens_MSK=s_tm, youdenJ_MSK=s_tm * (1 - fp_t),
            sens_TCGA=s_tt, youdenJ_TCGA=s_tt * (1 - fp_t),
            pos_cancer_convolved_MSK=pc_tm, youdenJ_convolved_MSK=pc_tm - fp_t,
            pos_cancer_convolved_TCGA=pc_tt, youdenJ_convolved_TCGA=pc_tt - fp_t,
            pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
            paired_gain_vs_discrete_TCGA=np.nan, paired_gain_95CI_lo_TCGA=np.nan,
            paired_gain_95CI_hi_TCGA=np.nan, paired_wilcoxon_P_TCGA=np.nan,
        ))

    # Matched-FP check at the evaluated discrete FP <= 1% operating point
    thr_matched = float(np.quantile(null_true_M, 1.0 - fp_disc1))
    fp_matched = float((null_true_M > thr_matched).mean())
    s_m_match = sens_at_thr(sc_M_on_M, pz_std, thr_matched)
    s_t_match = sens_at_thr(sc_M_on_T, pz_std, thr_matched)
    dg_mt, lo_mt, hi_mt, p_mt = paired_holdout_stats((sc_M_on_T > thr_matched).astype(float) @ pz_std, p_disc1_T)
    sum_rows.append(dict(
        model='Bayesian composite LLR (matched exact FP = 0.56% to discrete FP <= 1%, trained MSK)',
        FP=fp_matched, sens_MSK=s_m_match, youdenJ_MSK=s_m_match * (1 - fp_matched),
        sens_TCGA=s_t_match, youdenJ_TCGA=s_t_match * (1 - fp_matched),
        pos_cancer_convolved_MSK=convolved_pos_at_thr(sc_M_on_M, pz_std, null_sorted_M, thr_matched),
        youdenJ_convolved_MSK=convolved_pos_at_thr(sc_M_on_M, pz_std, null_sorted_M, thr_matched) - fp_matched,
        pos_cancer_convolved_TCGA=convolved_pos_at_thr(sc_M_on_T, pz_std, null_sorted_M, thr_matched),
        youdenJ_convolved_TCGA=convolved_pos_at_thr(sc_M_on_T, pz_std, null_sorted_M, thr_matched) - fp_matched,
        pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
        paired_gain_vs_discrete_TCGA=dg_mt, paired_gain_95CI_lo_TCGA=lo_mt,
        paired_gain_95CI_hi_TCGA=hi_mt, paired_wilcoxon_P_TCGA=p_mt,
    ))

    # Early-stage (median 0.30%) & finite-UMI (5,000 GE + subclonal jitter) under MSK FP <= 5%
    thr_5 = float(np.quantile(null_train_M, 0.95))
    fp_5 = float((null_true_M > thr_5).mean())
    s_early_M = sens_at_thr(sc_M_on_M_early, pz_std, thr_5)
    s_early_T = sens_at_thr(sc_M_on_T_early, pz_std, thr_5)
    dg_ea, lo_ea, hi_ea, p_ea = paired_holdout_stats((sc_M_on_T_early > thr_5).astype(float) @ pz_std, p_disc5_T_early)
    sum_rows.append(dict(
        model='Bayesian composite LLR (early-stage median VAF 0.30%; FP <= 5%, trained MSK)',
        FP=fp_5, sens_MSK=s_early_M, youdenJ_MSK=s_early_M * (1 - fp_5),
        sens_TCGA=s_early_T, youdenJ_TCGA=s_early_T * (1 - fp_5),
        pos_cancer_convolved_MSK=convolved_pos_at_thr(sc_M_on_M_early, pz_std, null_sorted_M, thr_5),
        youdenJ_convolved_MSK=convolved_pos_at_thr(sc_M_on_M_early, pz_std, null_sorted_M, thr_5) - fp_5,
        pos_cancer_convolved_TCGA=convolved_pos_at_thr(sc_M_on_T_early, pz_std, null_sorted_M, thr_5),
        youdenJ_convolved_TCGA=convolved_pos_at_thr(sc_M_on_T_early, pz_std, null_sorted_M, thr_5) - fp_5,
        pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
        paired_gain_vs_discrete_TCGA=dg_ea, paired_gain_95CI_lo_TCGA=lo_ea,
        paired_gain_95CI_hi_TCGA=hi_ea, paired_wilcoxon_P_TCGA=p_ea,
    ))

    s_umi_M = sens_at_thr(sc_M_on_M_umi, pz_umi, thr_5)
    s_umi_T = sens_at_thr(sc_M_on_T_umi, pz_umi, thr_5)
    dg_um, lo_um, hi_um, p_um = paired_holdout_stats((sc_M_on_T_umi > thr_5).astype(float) @ pz_umi, p_disc5_T)
    sum_rows.append(dict(
        model='Bayesian composite LLR (finite 5,000 GE UMI + subclonal jitter; FP <= 5%, trained MSK)',
        FP=fp_5, sens_MSK=s_umi_M, youdenJ_MSK=s_umi_M * (1 - fp_5),
        sens_TCGA=s_umi_T, youdenJ_TCGA=s_umi_T * (1 - fp_5),
        pos_cancer_convolved_MSK=convolved_pos_at_thr(sc_M_on_M_umi, pz_umi, null_sorted_M, thr_5),
        youdenJ_convolved_MSK=convolved_pos_at_thr(sc_M_on_M_umi, pz_umi, null_sorted_M, thr_5) - fp_5,
        pos_cancer_convolved_TCGA=convolved_pos_at_thr(sc_M_on_T_umi, pz_umi, null_sorted_M, thr_5),
        youdenJ_convolved_TCGA=convolved_pos_at_thr(sc_M_on_T_umi, pz_umi, null_sorted_M, thr_5) - fp_5,
        pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
        paired_gain_vs_discrete_TCGA=dg_um, paired_gain_95CI_lo_TCGA=lo_um,
        paired_gain_95CI_hi_TCGA=hi_um, paired_wilcoxon_P_TCGA=p_um,
    ))

    # Single-best-variant continuous VAF LLR ablation (max single hit only; no multi-hit summation, no trinucleotide context)
    rng_single = np.random.default_rng(1)
    null_train_M_max1 = simulate_null_scores(ratio_M, d_lam_sm, ctx_M, rng_single, n_mc=200000, use_ctx=False, agg_mode='max')
    null_true_M_max1 = simulate_null_scores(ratio_M, d_lam_true, ctx_M, rng_single, n_mc=200000, use_ctx=False, agg_mode='max')
    sc_M_on_M_max1, _ = eval_cancer_scores(oralM, ratio_M, ctx_M, sig_std, use_ctx=False, agg_mode='max')
    sc_M_on_T_max1, _ = eval_cancer_scores(oralT, ratio_M, ctx_M, sig_std, use_ctx=False, agg_mode='max')
    for budget_lbl, fp_b, d_vec_T in [('FP <= 1%', 0.01, p_disc1_T), ('FP <= 5%', 0.05, p_disc5_T)]:
        thr_mx = float(np.quantile(null_train_M_max1, 1.0 - fp_b))
        fp_mx = float((null_true_M_max1 > thr_mx).mean())
        s_mm_mx = sens_at_thr(sc_M_on_M_max1, pz_std, thr_mx)
        s_mt_mx = sens_at_thr(sc_M_on_T_max1, pz_std, thr_mx)
        p_ex_m = 1.0 - np.searchsorted(np.sort(null_true_M_max1), np.where(sc_M_on_M_max1 > thr_mx, -1.0, thr_mx), side='right') / len(null_true_M_max1)
        p_ex_t = 1.0 - np.searchsorted(np.sort(null_true_M_max1), np.where(sc_M_on_T_max1 > thr_mx, -1.0, thr_mx), side='right') / len(null_true_M_max1)
        pc_mm_mx = float((p_ex_m @ pz_std).mean())
        pc_mt_mx = float((p_ex_t @ pz_std).mean())
        b_vec_mx = (sc_M_on_T_max1 > thr_mx).astype(float) @ pz_std
        dg_mx, lo_mx, hi_mx, p_mx = paired_holdout_stats(b_vec_mx, d_vec_T)
        sum_rows.append(dict(
            model=f'Single-best-variant continuous VAF LLR (max-hit ablation, no multi-hit sum or context; {budget_lbl}, trained MSK)',
            FP=fp_mx, sens_MSK=s_mm_mx, youdenJ_MSK=s_mm_mx * (1 - fp_mx),
            sens_TCGA=s_mt_mx, youdenJ_TCGA=s_mt_mx * (1 - fp_mx),
            pos_cancer_convolved_MSK=pc_mm_mx, youdenJ_convolved_MSK=pc_mm_mx - fp_mx,
            pos_cancer_convolved_TCGA=pc_mt_mx, youdenJ_convolved_TCGA=pc_mt_mx - fp_mx,
            pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
            paired_gain_vs_discrete_TCGA=dg_mx, paired_gain_95CI_lo_TCGA=lo_mx,
            paired_gain_95CI_hi_TCGA=hi_mx, paired_wilcoxon_P_TCGA=p_mx,
        ))

    # Multimodal integration: Bayesian LLR (calibrated at FP <= 4.5%) OR paired arm-level CNA (lcWGS TF = 2*f >= 0.5%, FP=0.5%) -> combined FP <= 5%
    thr_4p5 = float(np.quantile(null_train_M, 1.0 - 0.045))
    fp_snv_4p5 = float((null_true_M > thr_4p5).mean())
    fp_multimodal = 1.0 - (1.0 - fp_snv_4p5) * (1.0 - cna_fp)
    f_z = np.exp(sig_std.mu + sig_std.s * np.linspace(-4.5, 4.5, 1601))
    cna_det_z = (2.0 * f_z >= cna_lod).astype(float) * cna_prevalence
    mm_vec_M = (1.0 - (1.0 - (sc_M_on_M > thr_4p5).astype(float)) * (1.0 - cna_det_z[None, :])) @ pz_std
    mm_vec_T = (1.0 - (1.0 - (sc_M_on_T > thr_4p5).astype(float)) * (1.0 - cna_det_z[None, :])) @ pz_std
    s_multi_M = float(mm_vec_M.mean())
    s_multi_T = float(mm_vec_T.mean())
    dg_mm, lo_mm, hi_mm, p_mm = paired_holdout_stats(mm_vec_T, p_disc5_T)
    sum_rows.append(dict(
        model='Multimodal Bayesian LLR + paired lcWGS CNA (total FP <= 5%, trained MSK)',
        FP=fp_multimodal, sens_MSK=s_multi_M, youdenJ_MSK=s_multi_M * (1 - fp_multimodal),
        sens_TCGA=s_multi_T, youdenJ_TCGA=s_multi_T * (1 - fp_multimodal),
        pos_cancer_convolved_MSK=s_multi_M + fp_multimodal * (1 - s_multi_M),
        youdenJ_convolved_MSK=s_multi_M * (1 - fp_multimodal),
        pos_cancer_convolved_TCGA=s_multi_T + fp_multimodal * (1 - s_multi_T),
        youdenJ_convolved_TCGA=s_multi_T * (1 - fp_multimodal),
        pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
        paired_gain_vs_discrete_TCGA=dg_mm, paired_gain_95CI_lo_TCGA=lo_mm,
        paired_gain_95CI_hi_TCGA=hi_mm, paired_wilcoxon_P_TCGA=p_mm,
    ))

    # Shallow lcWGS CNA analytical tumour-fraction LoD sensitivity sweep (TF = 2*f >= 1.0%, 2.5%, 5.0%)
    for tf_lod, tf_desc in [
        (0.010, 'CNA LoD TF >= 1.0%'),
        (0.025, 'CNA LoD TF >= 2.5%, Poell shallow lcWGS limit'),
        (0.050, 'CNA LoD TF >= 5.0%, standard ichorCNA limit'),
    ]:
        cna_det_tf = (2.0 * f_z >= tf_lod).astype(float) * cna_prevalence
        mm_tf_M = (1.0 - (1.0 - (sc_M_on_M > thr_4p5).astype(float)) * (1.0 - cna_det_tf[None, :])) @ pz_std
        mm_tf_T = (1.0 - (1.0 - (sc_M_on_T > thr_4p5).astype(float)) * (1.0 - cna_det_tf[None, :])) @ pz_std
        s_tf_M, s_tf_T = float(mm_tf_M.mean()), float(mm_tf_T.mean())
        dg_tf, lo_tf, hi_tf, p_tf = paired_holdout_stats(mm_tf_T, p_disc5_T)
        sum_rows.append(dict(
            model=f'Multimodal Bayesian LLR + lcWGS CNA sensitivity ({tf_desc}; total FP <= 5%, trained MSK)',
            FP=fp_multimodal, sens_MSK=s_tf_M, youdenJ_MSK=s_tf_M * (1 - fp_multimodal),
            sens_TCGA=s_tf_T, youdenJ_TCGA=s_tf_T * (1 - fp_multimodal),
            pos_cancer_convolved_MSK=s_tf_M + fp_multimodal * (1 - s_tf_M),
            youdenJ_convolved_MSK=s_tf_M * (1 - fp_multimodal),
            pos_cancer_convolved_TCGA=s_tf_T + fp_multimodal * (1 - s_tf_T),
            youdenJ_convolved_TCGA=s_tf_T * (1 - fp_multimodal),
            pAUC5_MSK=np.nan, pAUC5_TCGA=np.nan,
            paired_gain_vs_discrete_TCGA=dg_tf, paired_gain_95CI_lo_TCGA=lo_tf,
            paired_gain_95CI_hi_TCGA=hi_tf, paired_wilcoxon_P_TCGA=p_tf,
        ))

    for ref_lbl, pm, pt in [
        ('Discrete greedy VAF gating (FP <= 5%, trained MSK reference)', pauc_greedy_M, pauc_greedy_T),
        ('Background-aware Tier A (uniform gate pAUC reference)', pauc_tierA_M, pauc_tierA_T),
        ('Naive core-7 (uniform gate pAUC reference)', pauc_core7_M, pauc_core7_T),
    ]:
        sum_rows.append(dict(
            model=ref_lbl,
            FP=np.nan, sens_MSK=np.nan, youdenJ_MSK=np.nan, sens_TCGA=np.nan, youdenJ_TCGA=np.nan,
            pos_cancer_convolved_MSK=np.nan, youdenJ_convolved_MSK=np.nan,
            pos_cancer_convolved_TCGA=np.nan, youdenJ_convolved_TCGA=np.nan,
            pAUC5_MSK=pm, pAUC5_TCGA=pt,
            paired_gain_vs_discrete_TCGA=np.nan, paired_gain_95CI_lo_TCGA=np.nan,
            paired_gain_95CI_hi_TCGA=np.nan, paired_wilcoxon_P_TCGA=np.nan,
        ))

    llr_sum = pd.DataFrame(sum_rows)
    llr_sum.to_csv('results/bayesian_llr_summary.tsv', sep='\t', index=False)
    print('\n--- Continuous Bayesian composite LLR summary ---')
    print(llr_sum.round(4).to_string(index=False))

    # Export unit-level continuous Bayesian LLR weight lookup table
    p_atlas = np.maximum(unit_lr_df['prev'].fillna(0.0).to_numpy(), 0.002)
    cand_atlas_mask = (
        (unit_lr_df['prev'].fillna(0.0).to_numpy() >= 0.015)
        | (prev_df['prev_TCGA'].fillna(0.0).to_numpy() >= 0.015)
        | (prev_df['prev_MSK'].fillna(0.0).to_numpy() >= 0.015)
        | (unit_lr_df['tier'].to_numpy() == 'Tier A')
    )
    ratio_atlas = np.where(cand_atlas_mask[:, None], (p_atlas[:, None] * p_tum_bin[None, :]) / d_lam_sm, 0.0)
    ctx_atlas = _shared_ctx_bf(M_rep_all, n_rep_all, prior_w=8.0)

    vaf_lookup_pts = [
        (0.0002, '0p02pct'),
        (0.0005, '0p05pct'),
        (0.0010, '0p10pct'),
        (0.0020, '0p20pct'),
        (0.0050, '0p50pct'),
        (0.0100, '1p00pct'),
        (0.0200, '2p00pct'),
    ]
    vaf_lookup_bins = {
        lbl_v: int(np.clip(np.searchsorted(v_grid, vv, side='right') - 1, 0, len(v_grid) - 1))
        for vv, lbl_v in vaf_lookup_pts
    }

    tier_rank = {'Tier A': 0, 'Tier B': 1, 'Tier C': 2}
    unit_llr_rows = []
    for i_u, u in enumerate(allu):
        in_msk = bool(cand_M_mask[i_u])
        in_atl = bool(cand_atlas_mask[i_u])
        if not (in_msk or in_atl):
            continue
        g_u = u.split(':')[0]
        tr_u = str(unit_lr_df.loc[u, 'tier'])
        row_l = dict(
            unit=u,
            tier=tr_u,
            in_locked_MSK='Yes' if in_msk else 'No',
            in_atlas_combined='Yes' if in_atl else 'No',
            p_u_locked_MSK=float(p_M[i_u]) if in_msk else 0.0,
            p_u_atlas_combined=float(p_atlas[i_u]) if in_atl else 0.0,
            BF_ctx_APOBEC=float(ctx_atlas.get((g_u, 'APOBEC (TCW>T/G)'), 1.0)),
            BF_ctx_CpG=float(ctx_atlas.get((g_u, 'Aging CpG>TpG (NCG>T)'), 1.0)),
            BF_ctx_CtoA=float(ctx_atlas.get((g_u, 'C>A transversion'), 1.0)),
            BF_ctx_OtherSNV=float(ctx_atlas.get((g_u, 'Other SNV'), 1.0)),
            BF_ctx_Indel=float(ctx_atlas.get((g_u, 'Indel_or_MNV'), 1.0)),
            msk_base_LLR_0p10pct=float(np.log1p(ratio_M[i_u, vaf_lookup_bins['0p10pct']])) if in_msk else 0.0,
            msk_base_LLR_0p50pct=float(np.log1p(ratio_M[i_u, vaf_lookup_bins['0p50pct']])) if in_msk else 0.0,
        )
        for _, lbl_v in vaf_lookup_pts:
            row_l[f'atlas_base_LLR_{lbl_v}'] = float(np.log1p(ratio_atlas[i_u, vaf_lookup_bins[lbl_v]])) if in_atl else 0.0
        row_l['_sort_tier'] = tier_rank.get(tr_u, 9)
        row_l['_sort_prev'] = -float(unit_lr_df.loc[u, 'prev'])
        unit_llr_rows.append(row_l)

    unit_llr_df = pd.DataFrame(unit_llr_rows).sort_values(['_sort_tier', '_sort_prev', 'unit']).drop(columns=['_sort_tier', '_sort_prev'])
    unit_llr_df.to_csv('results/unit_llr_weights.tsv', sep='\t', index=False)
    print(f'\n--- Unit-level Bayesian LLR weights ({len(unit_llr_df)} units) ---')
    print(unit_llr_df[['unit', 'tier', 'in_locked_MSK', 'in_atlas_combined', 'p_u_atlas_combined', 'atlas_base_LLR_0p10pct', 'atlas_base_LLR_0p50pct']].head(12).round(4).to_string(index=False))

    # Export hyperparameter and Monte Carlo seed sensitivity checks
    hp_specs = [
        ('Locked MSK baseline (c=0.65, alpha=1.5, prev>=1.5%, alpha0=8, clip [0.70,2.34], seed=2026)', 0.65, 1.5, 0.015, 8.0, (0.70, 2.34), 2026),
        ('Lower tail smoothing constant (c = 0.25)', 0.25, 1.5, 0.015, 8.0, (0.70, 2.34), 2026),
        ('Matched discrete smoothing constant (c = 0.50)', 0.50, 1.5, 0.015, 8.0, (0.70, 2.34), 2026),
        ('Higher tail smoothing constant (c = 1.00)', 1.00, 1.5, 0.015, 8.0, (0.70, 2.34), 2026),
        ('Shallower tail decay exponent (alpha = 1.0)', 0.65, 1.0, 0.015, 8.0, (0.70, 2.34), 2026),
        ('Steeper tail decay exponent (alpha = 2.0)', 0.65, 2.0, 0.015, 8.0, (0.70, 2.34), 2026),
        ('Broader MSK candidate prevalence cutoff (prev >= 1.0%)', 0.65, 1.5, 0.010, 8.0, (0.70, 2.34), 2026),
        ('Matched discrete candidate prevalence cutoff (prev >= 2.0%)', 0.65, 1.5, 0.020, 8.0, (0.70, 2.34), 2026),
        ('Lighter context Dirichlet prior shrinkage (alpha0 = 4)', 0.65, 1.5, 0.015, 4.0, (0.70, 2.34), 2026),
        ('Heavier context Dirichlet prior shrinkage (alpha0 = 16)', 0.65, 1.5, 0.015, 16.0, (0.70, 2.34), 2026),
        ('Unclipped empirical Bayes context ratio (no [0.70, 2.34] cap)', 0.65, 1.5, 0.015, 8.0, None, 2026),
        ('Independent Monte Carlo calibration seed (seed = 42)', 0.65, 1.5, 0.015, 8.0, (0.70, 2.34), 42),
        ('Independent Monte Carlo calibration seed (seed = 101)', 0.65, 1.5, 0.015, 8.0, (0.70, 2.34), 101),
    ]
    llr_hp_rows = []
    for hp_lbl, c_sm, a_exp, prev_cut, m0_w, cl_b, sd_hp in hp_specs:
        ps_hp = (c_sm / N_ORAL) * (lod / v_grid) ** a_exp
        Lam_hp = L_fine.to_numpy() + ps_hp[None, :]
        d_hp = np.empty_like(Lam_hp)
        d_hp[:, :-1] = np.maximum(Lam_hp[:, :-1] - Lam_hp[:, 1:], 1e-10)
        d_hp[:, -1] = np.maximum(Lam_hp[:, -1], 1e-10)
        mask_hp = prev_df['prev_MSK'].fillna(0.0).to_numpy() >= prev_cut
        rat_hp = np.where(mask_hp[:, None], (p_M[:, None] * p_tum_bin[None, :]) / d_hp, 0.0)
        ctx_hp = build_context_bf(set(oralM), prior_w=m0_w, clip_bounds=cl_b)
        rng_hp = np.random.default_rng(sd_hp)
        nt_hp = simulate_null_scores(rat_hp, d_hp, ctx_hp, rng_hp, n_mc=200000, use_ctx=True)
        ne_hp = simulate_null_scores(rat_hp, d_lam_true, ctx_hp, rng_hp, n_mc=200000, use_ctx=True)
        scM_hp, _ = eval_cancer_scores(oralM, rat_hp, ctx_hp, sig_std, use_ctx=True)
        scT_hp, _ = eval_cancer_scores(oralT, rat_hp, ctx_hp, sig_std, use_ctx=True)
        th1_hp = float(np.quantile(nt_hp, 0.99))
        th5_hp = float(np.quantile(nt_hp, 0.95))
        fp1_hp = float((ne_hp > th1_hp).mean())
        fp5_hp = float((ne_hp > th5_hp).mean())
        sM1_hp = sens_at_thr(scM_hp, pz_std, th1_hp)
        sT1_hp = sens_at_thr(scT_hp, pz_std, th1_hp)
        sM5_hp = sens_at_thr(scM_hp, pz_std, th5_hp)
        sT5_hp = sens_at_thr(scT_hp, pz_std, th5_hp)
        dg1_hp, _, _, p1_hp = paired_holdout_stats((scT_hp > th1_hp).astype(float) @ pz_std, p_disc1_T)
        llr_hp_rows.append(dict(
            perturbation=hp_lbl,
            n_active_MSK_units=int(mask_hp.sum()),
            FP_at_1pct_budget=fp1_hp,
            sens_MSK_FP1pct=sM1_hp,
            sens_TCGA_FP1pct=sT1_hp,
            paired_gain_vs_discrete_TCGA_FP1pct=dg1_hp,
            paired_wilcoxon_P_TCGA_FP1pct=p1_hp,
            FP_at_5pct_budget=fp5_hp,
            sens_MSK_FP5pct=sM5_hp,
            sens_TCGA_FP5pct=sT5_hp,
        ))
    llr_hp_df = pd.DataFrame(llr_hp_rows)
    llr_hp_df.to_csv('results/llr_hyperparameter_sensitivity.tsv', sep='\t', index=False)
    print('\n--- Bayesian LLR hyperparameter and seed sensitivity ---')
    print(llr_hp_df.round(4).to_string(index=False))


if __name__ == '__main__':
    run_selection_and_bayesian_llr()
