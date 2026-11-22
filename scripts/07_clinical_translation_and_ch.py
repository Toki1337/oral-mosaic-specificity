# Shared-frailty calibration, cross-ancestry selection, blood clonal haematopoiesis, external stage validation, DCA, and two-step triage
import os
import sys
sys.path.insert(0, 'scripts/lib')
import json
import numpy as np
import pandas as pd
from annot import Annot
from llr import (
    build_context_bf as _shared_ctx_bf,
    build_llr_vaf_grid,
    build_tri_resolver,
    extract_normal_tri_probs,
    mut_motif_group,
    simulate_null_llr,
)
from scipy import stats
from core import (
    DX_TOTAL_BLOOD,
    DX_TOTAL_ORAL,
    GRID,
    N_ORAL,
    Signal,
    classify,
    dilute,
    evaluate,
    optimise,
    platform_unit_prevalence,
    tumour_units,
    unit_lambda,
    unit_molec,
)


def run_clinical_translation_and_ch():
    pd.set_option('display.width', 250)

    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    unit_lr_df = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)

    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oral_all = sorted(set(oralM) | set(oralT))
    tierA_u = sorted(unit_lr_df.index[unit_lr_df.tier == 'Tier A'])
    tierA_set = set(tierA_u)

    # Shared trinucleotide & MSK-trained Bayesian LLR setup
    tx = json.load(open('data/lawson/tx.json'))
    resolve_cancer_tri, tert_tri_map = build_tri_resolver(tx, n)

    allu = sorted(unit_lr_df.index)
    u_to_idx = {u: i for i, u in enumerate(allu)}
    prev_df, _ = platform_unit_prevalence(M, S, allu)

    lod = 0.0002
    k_rinse = 30
    L_base = unit_lambda(n, units=allu, grid=GRID)
    mol_base = unit_molec(n, allu)
    v_grid, _, d_lam_sm, d_lam_true, p_tum_bin = build_llr_vaf_grid(
        L_base, mol_base, k_eff=k_rinse, lod=lod, n_oral=N_ORAL,
    )
    n_rep_all, normal_tri_probs_by_u = extract_normal_tri_probs(n)

    M_rep_all = M[M.sid.isin(oral_all) & M.reportable].copy()
    M_rep_all['tri_key'] = [resolve_cancer_tri(r) for _, r in M_rep_all.iterrows()]

    p_M = np.maximum(prev_df['prev_MSK'].fillna(0.0).to_numpy(), 0.002)
    cand_M_mask = prev_df['prev_MSK'].fillna(0.0).to_numpy() >= 0.015
    ratio_M = np.where(cand_M_mask[:, None], (p_M[:, None] * p_tum_bin[None, :]) / d_lam_sm, 0.0)
    ctx_M = _shared_ctx_bf(M_rep_all[M_rep_all.sid.isin(set(oralM))], n_rep_all, prior_w=8.0)

    rng_ref = np.random.default_rng(2026)


    null_train_ref = simulate_null_llr(allu, ratio_M, d_lam_sm, v_grid, normal_tri_probs_by_u, ctx_M, rng_ref, n_mc=200000)
    thr_ref_1 = float(np.quantile(null_train_ref, 0.99))
    thr_ref_5 = float(np.quantile(null_train_ref, 0.95))
    thr_ref_4p5 = float(np.quantile(null_train_ref, 0.955))

    sig_std = Signal(0.0065, 1.90)
    sig_t12 = Signal(0.0080, 1.90)
    z_grid = np.linspace(-4.5, 4.5, 1601)
    pz_std = stats.norm.pdf(z_grid) * (z_grid[1] - z_grid[0])


    def score_tumour_matrix(sids, mut_df, sig_obj):
        fv = np.exp(sig_obj.mu + sig_obj.s * z_grid)
        bi = np.clip(np.searchsorted(v_grid, fv, side='right') - 1, 0, len(v_grid) - 1)
        vf = fv >= lod
        pt_calls = {}
        for sid, g_df in mut_df.groupby('sid'):
            ub = {}
            for _, r in g_df.iterrows():
                u = r['unit']
                bf = ctx_M.get((r['gene'], mut_motif_group(r['tri_key'])), 1.0)
                if u not in ub or bf > ub[u]:
                    ub[u] = bf
            pt_calls[sid] = list(ub.items())
        mats = []
        for sid in sids:
            sc = np.zeros_like(z_grid)
            for u, bf in pt_calls.get(sid, []):
                if u in u_to_idx and ratio_M[u_to_idx[u]].max() > 0:
                    sc[vf] += np.log1p(ratio_M[u_to_idx[u], bi[vf]] * bf)
            mats.append(sc)
        return np.array(mats), fv


    sc_M_std, fv_std = score_tumour_matrix(oralM, M_rep_all[M_rep_all.sid.isin(oralM)], sig_std)
    sc_T_std, _ = score_tumour_matrix(oralT, M_rep_all[M_rep_all.sid.isin(oralT)], sig_std)

    # ---------- Shared gamma-Poisson heavy-tail null calibration & Robustness ----------
    RG_std = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    L_r_std = dilute(L_base, k_rinse, grid=RG_std, mol=mol_base)
    L_r_std_opt = L_r_std + 0.5 / N_ORAL
    cand_M_std = [u for u in allu if prev_df.loc[u, 'prev_MSK'] >= 0.02]
    TUm = list(tumour_units(M, oralM))
    TUt = list(tumour_units(M, oralT))
    tau_d1 = optimise(L_r_std_opt.loc[cand_M_std], TUm, sig_std, lod, 0.01, grid=RG_std)
    tau_d5 = optimise(L_r_std_opt.loc[cand_M_std], TUm, sig_std, lod, 0.05, grid=RG_std)
    _, fp_d1_p, Lam_d1, _, _ = evaluate(tau_d1, L_r_std, TUm, sig_std)
    sd1_T, _, _, _, _ = evaluate(tau_d1, L_r_std, TUt, sig_std)
    _, fp_d5_p, Lam_d5, _, _ = evaluate(tau_d5, L_r_std, TUm, sig_std)
    sd5_T, _, _, _, _ = evaluate(tau_d5, L_r_std, TUt, sig_std)

    rng_frailty = np.random.default_rng(20)
    frailty_rows = []
    for f_lbl, r_g in [
        ('Independent Poisson (r -> inf)', None),
        ('Covariate-adjusted LMM frailty (r = 1.84)', 1.84),
        ('Moderate demographic frailty (r = 1.21)', 1.21),
        ('Unadjusted extreme frailty (r = 0.86)', 0.86),
    ]:
        nt_r = simulate_null_llr(allu, ratio_M, d_lam_sm, v_grid, normal_tri_probs_by_u, ctx_M, rng_frailty, n_mc=200000, r_gamma=r_g)
        ne_r = simulate_null_llr(allu, ratio_M, d_lam_true, v_grid, normal_tri_probs_by_u, ctx_M, rng_frailty, n_mc=200000, r_gamma=r_g)

        qbs = np.unique(np.concatenate([np.linspace(0.0005, 0.06, 80), [0.01, 0.05]]))
        thrs = [float(np.quantile(nt_r, 1.0 - q)) for q in qbs] + [-1.0]
        fps_c = np.array([float((ne_r > th).mean()) if th >= 0 else 1.0 for th in thrs])
        sTs_c = np.array([float(((sc_T_std > th) @ pz_std).mean()) if th >= 0 else 1.0 for th in thrs])
        sMs_c = np.array([float(((sc_M_std > th) @ pz_std).mean()) if th >= 0 else 1.0 for th in thrs])
        ord_i = np.argsort(fps_c)
        gx = np.linspace(0.0, 0.05, 500)
        pauc_T = float(np.trapezoid(np.interp(gx, np.concatenate([[0], fps_c[ord_i], [1]]), np.maximum.accumulate(np.concatenate([[0], sTs_c[ord_i], [1]]))), gx) / 0.05)
        pauc_M = float(np.trapezoid(np.interp(gx, np.concatenate([[0], fps_c[ord_i], [1]]), np.maximum.accumulate(np.concatenate([[0], sMs_c[ord_i], [1]]))), gx) / 0.05)

        for b_lbl, qb, thr_unadj, sd_T, fp_dp, Lam_d in [
            ('FP <= 1%', 0.01, thr_ref_1, sd1_T, fp_d1_p, Lam_d1),
            ('FP <= 5%', 0.05, thr_ref_5, sd5_T, fp_d5_p, Lam_d5),
        ]:
            fp_unadj = float((ne_r > thr_unadj).mean())
            thr_cal = float(np.quantile(nt_r, 1.0 - qb))
            fp_cal = float((ne_r > thr_cal).mean())
            sM = float(((sc_M_std > thr_cal) @ pz_std).mean())
            sT = float(((sc_T_std > thr_cal) @ pz_std).mean())
            fp_d_nb = fp_dp if r_g is None else float(1.0 - (r_g / (r_g + Lam_d)) ** r_g)
            frailty_rows.append(dict(
                frailty_model=f_lbl,
                gamma_shape_r=np.nan if r_g is None else r_g,
                budget=b_lbl,
                unadjusted_poisson_thr_FP=fp_unadj,
                frailty_calibrated_FP=fp_cal,
                sens_MSK=sM,
                youdenJ_MSK=sM * (1.0 - fp_cal),
                sens_TCGA=sT,
                youdenJ_TCGA=sT * (1.0 - fp_cal),
                discrete_gating_FP=fp_d_nb,
                discrete_sens_TCGA=sd_T,
                gain_vs_discrete_TCGA=sT - sd_T,
                pAUC5_MSK=pauc_M,
                pAUC5_TCGA=pauc_T,
            ))
    frailty_df = pd.DataFrame(frailty_rows)
    frailty_df.to_csv('results/frailty_bayes_llr.tsv', sep='\t', index=False)
    print('--- Gamma-Poisson shared-frailty calibration ---')
    print(frailty_df.round(4).to_string(index=False))

    # ---------- Cross-ancestry oral dNdScv conservation and matched blood CH burden ----------
    m5_oral = pd.read_excel('data/lawson/sp/MOESM5.xlsx', sheet_name='dNdScv_output_oral_epithelium')
    m5_blood = pd.read_excel('data/lawson/sp/MOESM5.xlsx', sheet_name='dNdScv_output_blood')
    m6_blood = pd.read_excel('data/lawson/sp/MOESM6.xlsx', sheet_name='sitednds_blood')
    y7 = pd.read_excel('data/ext_assays/yokoyama2025/scitranslmed.adq6740_Suppl_Tables.xlsx', sheet_name='Table S7', header=1)

    for df_x, col_g in [(m5_oral, 'gene_name'), (m5_blood, 'gene_name'), (y7, 'Gene')]:
        df_x['gene_clean'] = df_x[col_g].replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})

    m5_o = m5_oral[m5_oral['gene_clean'] != 'CDKN2A_ARF'].set_index('gene_clean')
    m5_b = m5_blood[m5_blood['gene_clean'] != 'CDKN2A_ARF'].set_index('gene_clean')
    y7_c = y7[y7['gene_clean'] != 'CDKN2A_ARF'].set_index('gene_clean')

    shared_dnds_genes = [g for g in y7_c.index if g in m5_o.index]
    dnds_rows = []
    for g in shared_dnds_genes:
        ro = m5_o.loc[g]
        ry = y7_c.loc[g]
        rb = m5_b.loc[g]
        dnds_rows.append(dict(
            gene=g,
            oral_UK_wmis=float(ro['wmis_cv']),
            oral_Japan_wmis=float(ry['wmis_cv']),
            oral_UK_wnon=float(ro['wnon_cv']),
            oral_Japan_wnon=float(ry['wnon_cv']),
            blood_UK_wmis=float(rb['wmis_cv']),
            blood_UK_wnon=float(rb['wnon_cv']),
            blood_UK_qglobalpos=float(rb['qglobalpos_cv']),
        ))
    dnds_df = pd.DataFrame(dnds_rows)
    dnds_df.to_csv('results/cross_ancestry_dnds.tsv', sep='\t', index=False)

    r_wnon_sp = stats.spearmanr(dnds_df['oral_UK_wnon'], dnds_df['oral_Japan_wnon'])
    r_wnon_pr = stats.pearsonr(np.log10(dnds_df['oral_UK_wnon'].clip(lower=0.1)), np.log10(dnds_df['oral_Japan_wnon'].clip(lower=0.1)))
    r_wmis_sp = stats.spearmanr(dnds_df['oral_UK_wmis'], dnds_df['oral_Japan_wmis'])
    r_wmis_pr = stats.pearsonr(np.log10(dnds_df['oral_UK_wmis'].clip(lower=0.1)), np.log10(dnds_df['oral_Japan_wmis'].clip(lower=0.1)))
    print(f'\n--- Cross-ancestry normal oral dNdScv conservation (n={len(dnds_df)} shared genes) ---')
    print(f'Truncating wnon_cv: Spearman rho = {r_wnon_sp.statistic:.3f} (P = {r_wnon_sp.pvalue:.3g}), log10 Pearson r = {r_wnon_pr.statistic:.3f} (P = {r_wnon_pr.pvalue:.3g})')
    print(f'Missense wmis_cv:   Spearman rho = {r_wmis_sp.statistic:.3f} (P = {r_wmis_sp.pvalue:.3g}), log10 Pearson r = {r_wmis_pr.statistic:.3f} (P = {r_wmis_pr.pvalue:.3g})')

    # Matched peripheral blood (N=371, 250,947x GE) vs oral epithelium (N=1,042, 693,208x GE)
    blood_sig_sites = m6_blood[m6_blood['qval'] < 0.05].groupby('gene').size().to_dict()
    # Within-gene neutral hotspot missense share observed in oral epithelium for hotspot oncogenes
    oral_hs_share = {}
    for g_hs in ['HRAS', 'PIK3CA', 'NFE2L2', 'FBXW7']:
        n_g_mis = len(n[(n.gene == g_hs) & n.impact.isin(['Missense', 'Inframe_indel'])])
        n_g_rep = len(n[(n.gene == g_hs) & (n.unit == f'{g_hs}:hotspot')])
        oral_hs_share[g_hs] = n_g_rep / max(n_g_mis, 1)

    panel_groups_blood = [
        ('Canonical CH gene', 'DNMT3A'),
        ('Canonical CH gene', 'TET2'),
        ('Canonical CH gene', 'ASXL1'),
        ('Canonical CH gene', 'PPM1D'),
        ('Canonical CH gene', 'TP53'),
        ('Canonical CH gene', 'CHEK2'),
        ('Canonical CH gene', 'ATM'),
        ('Canonical CH gene', 'CBL'),
        ('Tier A coding OSCC gene', 'CDKN2A'),
        ('Tier A coding OSCC gene', 'CASP8'),
        ('Tier A coding OSCC gene', 'HRAS'),
        ('Tier A coding OSCC gene', 'PIK3CA'),
        ('Tier A coding OSCC gene', 'NFE2L2'),
        ('Tier A coding OSCC gene', 'FBXW7'),
        ('Oral field-colonising Tier C/B gene', 'NOTCH1'),
        ('Oral field-colonising Tier C/B gene', 'FAT1'),
        ('Oral field-colonising Tier C/B gene', 'NOTCH2'),
        ('Oral field-colonising Tier C/B gene', 'AJUBA'),
        ('Oral field-colonising Tier C/B gene', 'KMT2D'),
    ]

    blood_rows = []
    for cat_b, g in panel_groups_blood:
        rb = m5_b.loc[g]
        ro = m5_o.loc[g]
        b_mis = int(rb['n_mis'])
        b_trunc = int(rb['n_non'] + rb['n_spl'] + rb['n_ind'])
        b_nonsyn = b_mis + b_trunc
        o_nonsyn = int(ro['n_mis'] + ro['n_non'] + ro['n_spl'] + ro['n_ind'])
        # Reportable calls in blood under clinical reportability rules:
        if g in ('TP53', 'CDKN2A'):
            b_rep_est = float(b_mis + b_trunc)
        elif g in ('HRAS', 'PIK3CA', 'NFE2L2', 'FBXW7'):
            b_rep_est = float(b_mis) * oral_hs_share[g]
        else:
            b_rep_est = float(b_trunc)
        blood_rows.append(dict(
            compartment_category=cat_b,
            gene=g,
            blood_nonsyn_calls=b_nonsyn,
            blood_mis_calls=b_mis,
            blood_trunc_calls=b_trunc,
            blood_reportable_calls_est=b_rep_est,
            blood_nonsyn_per_1000GE=1000.0 * b_nonsyn / DX_TOTAL_BLOOD,
            blood_reportable_per_1000GE=1000.0 * b_rep_est / DX_TOTAL_BLOOD,
            blood_wmis=float(rb['wmis_cv']),
            blood_wnon=float(rb['wnon_cv']),
            blood_qglobalpos=float(rb['qglobalpos_cv']),
            blood_selected_hotspots_q05=int(blood_sig_sites.get(g, 0)),
            oral_nonsyn_per_1000GE=1000.0 * o_nonsyn / DX_TOTAL_ORAL,
            oral_wmis=float(ro['wmis_cv']),
            oral_wnon=float(ro['wnon_cv']),
            blood_to_oral_nonsyn_ratio=(b_nonsyn / DX_TOTAL_BLOOD) / max(o_nonsyn / DX_TOTAL_ORAL, 1e-9),
        ))
    blood_df = pd.DataFrame(blood_rows)
    blood_df.to_csv('results/blood_ch_burden.tsv', sep='\t', index=False)

    ch5_df = blood_df[blood_df['gene'].isin(['DNMT3A', 'TET2', 'ASXL1', 'PPM1D', 'TP53'])]
    ta6_df = blood_df[blood_df['compartment_category'] == 'Tier A coding OSCC gene']
    mu_blood_ch5_ns = float(ch5_df['blood_nonsyn_per_1000GE'].sum())
    mu_blood_ch5_rep = float(ch5_df['blood_reportable_per_1000GE'].sum())
    mu_blood_ta6_rep = float(ta6_df['blood_reportable_per_1000GE'].sum())

    # Dual-compartment salivary DNA admixture (mucosal epithelium + unsubtracted circulating leukocytes)
    mu_oral_ta = float(mol_base.loc[tierA_u].sum() * 1000.0)
    core7_u = [u for u in allu if u.split(':')[0] in ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8']]
    mu_oral_c7 = float(mol_base.loc[core7_u].sum() * 1000.0)

    blood_idx = blood_df.set_index('gene')
    ch5_units_vaf = ['DNMT3A:trunc', 'TET2:trunc', 'ASXL1:trunc', 'PPM1D:trunc', 'TP53:trunc', 'TP53:mis']
    ta6_units_vaf = ['CDKN2A:trunc', 'CDKN2A:mis', 'CASP8:trunc', 'HRAS:hotspot', 'PIK3CA:hotspot', 'NFE2L2:hotspot', 'FBXW7:hotspot']
    u_blood_mu = {}
    for u_v in ch5_units_vaf + ta6_units_vaf:
        g_v, cls_v = u_v.split(':')
        rb_row = blood_idx.loc[g_v]
        if cls_v == 'trunc':
            c_bv = float(rb_row['blood_trunc_calls'])
        elif cls_v == 'mis':
            c_bv = float(rb_row['blood_mis_calls'])
        else:
            c_bv = float(rb_row['blood_mis_calls']) * oral_hs_share[g_v]
        u_blood_mu[u_v] = c_bv / DX_TOTAL_BLOOD

    mu_oral_tp53 = float(mol_base.loc[['TP53:trunc', 'TP53:mis']].sum() * 1000.0)
    mu_blood_tp53 = float((u_blood_mu['TP53:trunc'] + u_blood_mu['TP53:mis']) * 1000.0)

    admix_rows = []
    for w_wbc in [0.0, 0.30, 0.50, 0.70]:
        w_epi = 1.0 - w_wbc
        if w_wbc > 0.0:
            t_b05 = 0.0005 / w_wbc
            t_b10 = 0.0010 / w_wbc
            L_b_vaf = dilute(L_base, 1, grid=[t_b05, t_b10], mol=mol_base)
            lam_ch5_05 = sum(u_blood_mu[u_v] * float(L_b_vaf.loc[u_v, t_b05]) / max(float(mol_base[u_v]), 1e-9) for u_v in ch5_units_vaf)
            lam_ch5_10 = sum(u_blood_mu[u_v] * float(L_b_vaf.loc[u_v, t_b10]) / max(float(mol_base[u_v]), 1e-9) for u_v in ch5_units_vaf)
            lam_ta_05 = sum(u_blood_mu[u_v] * float(L_b_vaf.loc[u_v, t_b05]) / max(float(mol_base[u_v]), 1e-9) for u_v in ta6_units_vaf)
            lam_ta_10 = sum(u_blood_mu[u_v] * float(L_b_vaf.loc[u_v, t_b10]) / max(float(mol_base[u_v]), 1e-9) for u_v in ta6_units_vaf)
            fp_vaf_ch5_05 = 1.0 - np.exp(-lam_ch5_05)
            fp_vaf_ch5_10 = 1.0 - np.exp(-lam_ch5_10)
            fp_vaf_ta_05 = 1.0 - np.exp(-lam_ta_05)
            fp_vaf_ta_10 = 1.0 - np.exp(-lam_ta_10)
        else:
            fp_vaf_ch5_05 = fp_vaf_ch5_10 = fp_vaf_ta_05 = fp_vaf_ta_10 = 0.0
        for tot_ge in [1000, 3000]:
            ge_e = (tot_ge / 1000.0) * w_epi
            ge_b = (tot_ge / 1000.0) * w_wbc
            fp_wbc_ch5_rep = 1.0 - np.exp(-ge_b * mu_blood_ch5_rep)
            fp_wbc_ch5_ns = 1.0 - np.exp(-ge_b * mu_blood_ch5_ns)
            fp_wbc_ta_rep = 1.0 - np.exp(-ge_b * mu_blood_ta6_rep)
            fp_dual_ta_1mol = 1.0 - np.exp(-(ge_e * mu_oral_ta + ge_b * mu_blood_ta6_rep))
            fp_dual_pancan_1mol = 1.0 - np.exp(-(ge_e * mu_oral_c7 + ge_b * mu_blood_ch5_rep))
            admix_rows.append(dict(
                wbc_DNA_fraction=w_wbc,
                epithelial_DNA_fraction=w_epi,
                total_saliva_GE=tot_ge,
                wbc_CH5_reportable_FP=fp_wbc_ch5_rep,
                wbc_CH5_nonsyn_FP=fp_wbc_ch5_ns,
                wbc_TierA_reportable_FP=fp_wbc_ta_rep,
                dual_compartment_TierA_single_mol_FP=fp_dual_ta_1mol,
                dual_compartment_pan_cancer_CH_core7_FP=fp_dual_pancan_1mol,
                wbc_CH5_rinse_0p05pct_FP=fp_vaf_ch5_05,
                wbc_CH5_rinse_0p10pct_FP=fp_vaf_ch5_10,
                wbc_TierA_rinse_0p05pct_FP=fp_vaf_ta_05,
                wbc_TierA_rinse_0p10pct_FP=fp_vaf_ta_10,
            ))
    admix_df = pd.DataFrame(admix_rows)
    admix_df.to_csv('results/saliva_wbc_admixture.tsv', sep='\t', index=False)
    print('\n--- Matched peripheral-blood CH vs Tier A burden ---')
    print(f'5-gene CH blood burden: {mu_blood_ch5_ns:.2f} nonsyn / 1,000 blood GE ({mu_blood_ch5_rep:.2f} reportable / 1,000 blood GE)')
    print(f'6-gene coding Tier A blood burden: {mu_blood_ta6_rep:.3f} reportable / 1,000 blood GE ({mu_blood_ch5_rep/mu_blood_ta6_rep:.0f}-fold lower; all 6 q >= {ta6_df.blood_qglobalpos.min():.2f})')
    print(f'TP53 reportable density: oral {mu_oral_tp53:.2f} vs blood {mu_blood_tp53:.3f} / 1,000 GE ({mu_oral_tp53/mu_blood_tp53:.1f}-fold lower in blood)')
    print(admix_df.round(4).to_string(index=False))

    # ---------- External TERTp/CNA-quiet cohorts and AJCC stage validation (Muijlwijk 2024, Barthel 2017) ----------
    A_ann = Annot()
    TERT_POS = {1295228: 'C228T', 1295250: 'C250T', 1295242: 'CC242TT', 1295243: 'CC243TT'}

    mu_path = 'data/ext_cohorts/muijlwijk2024_MOESM4.xlsx'
    s1_tcga_cna = pd.read_excel(mu_path, sheet_name='1. TCGA cohort', header=2)
    s2_oc = pd.read_excel(mu_path, sheet_name='2. OCSCC cohort')
    s3_var = pd.read_excel(mu_path, sheet_name='3. List of all somatic variants')

    s2_screened = s2_oc[s2_oc['Final_classification'].isin(['CNA_other', 'CNA_quiet'])].copy()
    s2_seq144 = s2_screened[s2_screened['TERT_mut'].isin(['Mutated', 'WT'])].copy()
    s2_seq144['sid'] = 'MUIJ_' + s2_seq144['Sample'].astype(str)

    # Annotate VCF-anchored somatic calls in Sheet 3
    out_ann = []
    for ch, pos, ref, alt in zip(s3_var['CHROM'].astype(str).str.replace('chr', ''), s3_var['POS'], s3_var['REF'], s3_var['ALT']):
        ref = '' if (ref in ('-', None) or pd.isna(ref)) else str(ref)
        alt = '' if (alt in ('-', None) or pd.isna(alt)) else str(alt)
        pos = int(pos)
        if ch == '5' and pos in TERT_POS and ref[:1] == 'G' and alt[:1] == 'A':
            out_ann.append(('TERT', 'Promoter_hotspot', TERT_POS[pos], None))
        elif len(ref) == 1 and len(alt) == 1:
            out_ann.append(A_ann.snv(ch, pos, ref, alt))
        elif len(ref) == len(alt) and len(ref) > 1:
            out_ann.append(A_ann.mnv(ch, pos, ref, alt))
        else:
            out_ann.append(A_ann.indel(ch, pos, ref, alt))

    df_mu = s3_var.copy()
    df_mu[['gene', 'impact', 'aa', 'codon']] = pd.DataFrame(out_ann, index=df_mu.index)
    df_mu['gene'] = df_mu['gene'].replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
    df_mu = df_mu[df_mu['gene'].notna()].copy()
    df_mu['sid'] = 'MUIJ_' + df_mu['Sample'].astype(str)
    df_mu['ref'] = df_mu['REF'].astype(str)
    df_mu['alt'] = df_mu['ALT'].astype(str)
    df_mu['pos'] = df_mu['POS'].astype(int)
    df_mu_cls = classify(df_mu, gcol='gene')
    mu_rep = df_mu_cls[df_mu_cls['sid'].isin(s2_seq144['sid']) & df_mu_cls['reportable']].copy()
    mu_rep['tri_key'] = [resolve_cancer_tri(r) for _, r in mu_rep.iterrows()]

    # Barthel 2017 TCGA-HNSC WGS Oral Cavity (n = 32)
    barthel_csv = 'data/ext_cohorts/barthel2017_tcga_hnsc_tertp_calls.csv'
    if os.path.exists(barthel_csv):
        bdf = pd.read_csv(barthel_csv)
    else:
        bdf_raw = pd.read_excel('data/ext_cohorts/barthel2017_Suppl_Table1.xlsx')
        bdf = bdf_raw[bdf_raw['cancer_type'] == 'HNSC'].rename(columns={'sample_id': 'patient'})
    bdf['pid'] = bdf['patient'].astype(str).str[:12]
    oralT_df = S[(S.cohort == 'TCGA') & S.oral].copy()
    m_barthel = oralT_df.merge(bdf, on='pid')
    wgs_sids = sorted(m_barthel['sid'])
    extra_tert = []
    for _, rb in m_barthel[m_barthel['TERTpmut'] == 'Mutant'].iterrows():
        pos_t = 1295250 if rb['site_mut'] == 'C250T' else 1295228
        extra_tert.append(dict(
            sid=rb['sid'], gene='TERT', unit='TERT:promoter', impact='Promoter_hotspot',
            pos=pos_t, ref='G', alt='A', reportable=True, tri_key=str(tert_tri_map.get(pos_t, 'CCC>T')),
        ))
    M_wgs_exome = M_rep_all[M_rep_all.sid.isin(wgs_sids)].copy()
    M_wgs_full = pd.concat([M_wgs_exome, pd.DataFrame(extra_tert)], ignore_index=True)

    # Per-patient TCGA CNA classification (Muijlwijk 2024 Sheet 1: n=284 HPV-negative TCGA oral cancers)
    ot_cna = oralT_df.merge(s1_tcga_cna[['Patient ID', 'CNA-classification']], left_on='pid', right_on='Patient ID')
    tcga_cna_map = {r['sid']: (1.0 if r['CNA-classification'] == 'CNA-other' else 0.0) for _, r in ot_cna.iterrows()}
    mu_cna_map = {r['sid']: (1.0 if r['Final_classification'] == 'CNA_other' else 0.0) for _, r in s2_seq144.iterrows()}

    # Clinical AJCC Staging in TCGA (data/tcga_hnsc/clinical.tsv)
    cl = pd.read_csv('data/tcga_hnsc/clinical.tsv', sep='\t', low_memory=False)
    cl_o = cl[cl['sample'].isin(oralT)].copy()


    def norm_stage(s):
        if pd.isna(s):
            return None
        s = str(s).strip()
        if s == 'Stage I':
            return 'Stage I'
        if s == 'Stage II':
            return 'Stage II'
        if s == 'Stage III':
            return 'Stage III'
        if s.startswith('Stage IV'):
            return 'Stage IV'
        return None


    def norm_T(t):
        if pd.isna(t):
            return None
        t = str(t).strip()
        for k_t in ('T1', 'T2', 'T3', 'T4'):
            if t.startswith(k_t):
                return k_t
        return None


    cl_o['ajcc_stage'] = cl_o['pathologic_stage'].map(norm_stage).fillna(cl_o['clinical_stage'].map(norm_stage))
    cl_o['T_cat'] = cl_o['pT'].map(norm_T).fillna(cl_o['cT'].map(norm_T))


    def eval_cohort_row(label, sids, mut_df, sig_obj=sig_std, cna_map=None, disc_m_df=None):
        sc_mat, fv = score_tumour_matrix(sids, mut_df, sig_obj)
        ta_hits = sum(1 for s in sids if len(set(mut_df[mut_df.sid == s]['unit']) & tierA_set) > 0)
        tertp_hits = sum(1 for s in sids if 'TERT:promoter' in set(mut_df[mut_df.sid == s]['unit']))
        b1_vec = (sc_mat > thr_ref_1).astype(float) @ pz_std
        b5_vec = (sc_mat > thr_ref_5).astype(float) @ pz_std
        b1 = float(b1_vec.mean())
        b5 = float(b5_vec.mean())
        cna_det_vec = (2.0 * fv >= 0.005).astype(float)  # tumour DNA fraction TF = 2 * fv >= 0.5%
        if cna_map is None:
            cna_mat = np.full((len(sids), len(fv)), 0.78) * cna_det_vec[None, :]
            cna_prev_val = 0.78
        else:
            c_vec = np.array([cna_map[s] for s in sids], dtype=float)
            cna_mat = c_vec[:, None] * cna_det_vec[None, :]
            cna_prev_val = float(c_vec.mean())
        m5 = float(((1.0 - (1.0 - (sc_mat > thr_ref_4p5).astype(float)) * (1.0 - cna_mat)) @ pz_std).mean())
        if disc_m_df is not None:
            tu_sub = list(tumour_units(disc_m_df, sids))
            d1, _, _, _, _ = evaluate(tau_d1, L_r_std, tu_sub, sig_obj)
            d5, _, _, _, _ = evaluate(tau_d5, L_r_std, tu_sub, sig_obj)
            d1_vec = np.array([
                float(sig_obj.S(min([tau_d1[u] for u in us if u in tau_d1 and np.isfinite(tau_d1[u])])))
                if any(u in tau_d1 and np.isfinite(tau_d1[u]) for u in us) else 0.0
                for us in tu_sub
            ])
            diff_1 = b1_vec - d1_vec
            rng_ci = np.random.default_rng(42)
            idx_ci = rng_ci.integers(0, len(diff_1), size=(10000, len(diff_1)))
            lo_1, hi_1 = np.quantile(diff_1[idx_ci].mean(axis=1), [0.025, 0.975])
            p_w1 = 1.0 if np.allclose(diff_1, 0.0) else float(stats.wilcoxon(b1_vec, d1_vec, zero_method='wilcox', alternative='two-sided').pvalue)
            gain_1 = float(diff_1.mean())
        else:
            d1 = d5 = gain_1 = lo_1 = hi_1 = p_w1 = np.nan
        return dict(
            cohort_stratum=label,
            n_patients=len(sids),
            TERTp_prev=tertp_hits / len(sids),
            TierA_prev=ta_hits / len(sids),
            somatic_CNA_prev=cna_prev_val,
            discrete_sens_FP1pct=d1,
            bayes_LLR_sens_FP1pct=b1,
            paired_gain_FP1pct=gain_1,
            paired_gain_95CI_lo_FP1pct=float(lo_1),
            paired_gain_95CI_hi_FP1pct=float(hi_1),
            paired_test_P_FP1pct=p_w1,
            discrete_sens_FP5pct=d5,
            bayes_LLR_sens_FP5pct=b5,
            multimodal_LLR_CNA_sens_FP5pct=m5,
        )


    q_mu_sids = sorted(s2_seq144[s2_seq144['Final_classification'] == 'CNA_quiet']['sid'])
    o_mu_sids = sorted(s2_seq144[s2_seq144['Final_classification'] == 'CNA_other']['sid'])
    all_mu_sids = sorted(s2_seq144['sid'])

    q_tcga_sids = sorted(ot_cna[ot_cna['CNA-classification'] == 'CNA-quiet']['sid'])
    o_tcga_sids = sorted(ot_cna[ot_cna['CNA-classification'] == 'CNA-other']['sid'])
    all_tcga_cna_sids = sorted(ot_cna['sid'])


    def eval_muijlwijk_ipw_row(label, pop_sub):
        n_pop = len(pop_sub)
        n_q = int((pop_sub['Final_classification'] == 'CNA_quiet').sum())
        n_o = int((pop_sub['Final_classification'] == 'CNA_other').sum())
        w_q, w_o = n_q / n_pop, n_o / n_pop
        seq_sub = s2_seq144[s2_seq144['Sample'].isin(pop_sub['Sample'])]
        qs = sorted(seq_sub[seq_sub['Final_classification'] == 'CNA_quiet']['sid'])
        os_ = sorted(seq_sub[seq_sub['Final_classification'] == 'CNA_other']['sid'])
        rq = eval_cohort_row('q', qs, mu_rep, sig_std, mu_cna_map, mu_rep)
        ro = eval_cohort_row('o', os_, mu_rep, sig_std, mu_cna_map, mu_rep)
        sc_q, _ = score_tumour_matrix(qs, mu_rep, sig_std)
        sc_o, _ = score_tumour_matrix(os_, mu_rep, sig_std)
        b1_q = (sc_q > thr_ref_1).astype(float) @ pz_std
        b1_o = (sc_o > thr_ref_1).astype(float) @ pz_std
        tu_q = list(tumour_units(mu_rep, qs))
        tu_o = list(tumour_units(mu_rep, os_))
        d1_q = np.array([float(sig_std.S(min([tau_d1[u] for u in us if u in tau_d1 and np.isfinite(tau_d1[u])]))) if any(u in tau_d1 and np.isfinite(tau_d1[u]) for u in us) else 0.0 for us in tu_q])
        d1_o = np.array([float(sig_std.S(min([tau_d1[u] for u in us if u in tau_d1 and np.isfinite(tau_d1[u])]))) if any(u in tau_d1 and np.isfinite(tau_d1[u]) for u in us) else 0.0 for us in tu_o])
        diff_q, diff_o = b1_q - d1_q, b1_o - d1_o
        rng_ipw = np.random.default_rng(42)
        boot_ipw = w_q * diff_q[rng_ipw.integers(0, len(diff_q), size=(10000, len(diff_q)))].mean(axis=1) + w_o * diff_o[rng_ipw.integers(0, len(diff_o), size=(10000, len(diff_o)))].mean(axis=1)
        lo_ipw, hi_ipw = np.quantile(boot_ipw, [0.025, 0.975])
        gain_ipw = w_q * rq['paired_gain_FP1pct'] + w_o * ro['paired_gain_FP1pct']
        se_ipw = float(boot_ipw.std(ddof=1))
        p_ipw = float(2.0 * stats.norm.sf(abs(gain_ipw) / se_ipw)) if se_ipw > 0 else 1.0
        out = dict(cohort_stratum=label, n_patients=n_pop)
        for k_m in ['TERTp_prev', 'TierA_prev', 'somatic_CNA_prev', 'discrete_sens_FP1pct', 'bayes_LLR_sens_FP1pct']:
            out[k_m] = w_q * rq[k_m] + w_o * ro[k_m]
        out['paired_gain_FP1pct'] = w_q * rq['paired_gain_FP1pct'] + w_o * ro['paired_gain_FP1pct']
        out['paired_gain_95CI_lo_FP1pct'] = float(lo_ipw)
        out['paired_gain_95CI_hi_FP1pct'] = float(hi_ipw)
        out['paired_test_P_FP1pct'] = p_ipw
        for k_m in ['discrete_sens_FP5pct', 'bayes_LLR_sens_FP5pct', 'multimodal_LLR_CNA_sens_FP5pct']:
            out[k_m] = w_q * rq[k_m] + w_o * ro[k_m]
        return out


    ext_val_rows = [
        eval_cohort_row('Barthel 2017 TCGA Oral Cavity WGS subset (exome-only baseline)', wgs_sids, M_wgs_exome, sig_std, None, M),
        eval_cohort_row('Barthel 2017 TCGA Oral Cavity WGS-complete (+ TERT promoter)', wgs_sids, M_wgs_full, sig_std, None, pd.concat([M, pd.DataFrame(extra_tert)], ignore_index=True)),
        eval_cohort_row('Muijlwijk 2024 Primary OCSCC: CNA-quiet diploid census (lcWGS CNA = 0%)', q_mu_sids, mu_rep, sig_std, mu_cna_map, mu_rep),
        eval_cohort_row('Muijlwijk 2024 Primary OCSCC: CNA-other sequenced subset (lcWGS CNA = 100%)', o_mu_sids, mu_rep, sig_std, mu_cna_map, mu_rep),
        eval_cohort_row('Muijlwijk 2024 Primary OCSCC: All 144 TERTp + 29-gene + lcWGS tumours', all_mu_sids, mu_rep, sig_std, mu_cna_map, mu_rep),
        eval_muijlwijk_ipw_row('Muijlwijk 2024 Primary OCSCC: IPW population estimate across all 802 screened cases', s2_screened),
        eval_muijlwijk_ipw_row('Muijlwijk 2024 Primary OCSCC: AJCC8 Stage I IPW estimate (26 CNA-quiet, 209 CNA-other)', s2_screened[s2_screened['Disease_stage8'] == 'Stage I']),
        eval_muijlwijk_ipw_row('Muijlwijk 2024 Primary OCSCC: AJCC8 Stage I-II IPW estimate (47 CNA-quiet, 333 CNA-other)', s2_screened[s2_screened['Disease_stage8_cat'] == 'Stage I-II']),
        eval_cohort_row('TCGA HPV-neg Oral Cavity: CNA-quiet diploid stratum (measured CNA = 0%)', q_tcga_sids, M_rep_all[M_rep_all.sid.isin(q_tcga_sids)], sig_std, tcga_cna_map, M),
        eval_cohort_row('TCGA HPV-neg Oral Cavity: CNA-other aneuploid stratum (measured CNA = 100%)', o_tcga_sids, M_rep_all[M_rep_all.sid.isin(o_tcga_sids)], sig_std, tcga_cna_map, M),
        eval_cohort_row('TCGA HPV-neg Oral Cavity: All 284 patients with empirical per-patient CNA', all_tcga_cna_sids, M_rep_all[M_rep_all.sid.isin(all_tcga_cna_sids)], sig_std, tcga_cna_map, M),
        eval_cohort_row('TCGA Oral Cavity: AJCC Stage I (standard shedding 0.65%)', sorted(cl_o[cl_o['ajcc_stage'] == 'Stage I']['sample']), M_rep_all, sig_std, None, M),
        eval_cohort_row('TCGA Oral Cavity: AJCC Stage I (empirical T1-T2 shedding 0.80%)', sorted(cl_o[cl_o['ajcc_stage'] == 'Stage I']['sample']), M_rep_all, sig_t12, None, M),
        eval_cohort_row('TCGA Oral Cavity: AJCC Stage II (standard shedding 0.65%)', sorted(cl_o[cl_o['ajcc_stage'] == 'Stage II']['sample']), M_rep_all, sig_std, None, M),
        eval_cohort_row('TCGA Oral Cavity: AJCC Stage I-II early node-negative (standard 0.65%)', sorted(cl_o[cl_o['ajcc_stage'].isin(['Stage I', 'Stage II'])]['sample']), M_rep_all, sig_std, None, M),
        eval_cohort_row('TCGA Oral Cavity: AJCC Stage I-II early node-negative (T1-T2 0.80%)', sorted(cl_o[cl_o['ajcc_stage'].isin(['Stage I', 'Stage II'])]['sample']), M_rep_all, sig_t12, None, M),
        eval_cohort_row('TCGA Oral Cavity: AJCC Stage III-IV advanced (standard shedding 0.65%)', sorted(cl_o[cl_o['ajcc_stage'].isin(['Stage III', 'Stage IV'])]['sample']), M_rep_all, sig_std, None, M),
        eval_cohort_row('TCGA Oral Cavity: Primary tumour T1 <= 2 cm (standard shedding 0.65%)', sorted(cl_o[cl_o['T_cat'] == 'T1']['sample']), M_rep_all, sig_std, None, M),
        eval_cohort_row('MSK Oral Cavity: Primary tumours (TERTp assayed, standard 0.65%)', sorted(S[(S.cohort == 'MSK') & S.oral & (S.sample_type == 'Primary')].sid), M_rep_all, sig_std, None, M),
        eval_cohort_row('MSK Oral Cavity: Primary tumours (TERTp assayed, T1-T2 shedding 0.80%)', sorted(S[(S.cohort == 'MSK') & S.oral & (S.sample_type == 'Primary')].sid), M_rep_all, sig_t12, None, M),
    ]
    ext_val_df = pd.DataFrame(ext_val_rows)
    ext_val_df.to_csv('results/external_tertp_cna_and_stage.tsv', sep='\t', index=False)

    n_mu_screened = len(s2_screened)
    n_mu_cna_other_all = int((s2_screened['Final_classification'] == 'CNA_other').sum())
    n_mu_cna_quiet_ta = sum(1 for s in q_mu_sids if len(set(mu_rep[mu_rep.sid == s]['unit']) & tierA_set) > 0)
    n_mu_cna_other_ta = sum(1 for s in o_mu_sids if len(set(mu_rep[mu_rep.sid == s]['unit']) & tierA_set) > 0)
    or_mu_ta, p_mu_ta = stats.fisher_exact([[n_mu_cna_quiet_ta, len(q_mu_sids) - n_mu_cna_quiet_ta], [n_mu_cna_other_ta, len(o_mu_sids) - n_mu_cna_other_ta]])

    # AJCC8 early-stage CNA-quiet enrichment & census tissue coverage in Muijlwijk 2024 (N=802)
    mu_st12 = s2_screened[s2_screened['Disease_stage8_cat'] == 'Stage I-II']
    mu_st34 = s2_screened[s2_screened['Disease_stage8_cat'] == 'Stage III-IV']
    mu_st1 = s2_screened[s2_screened['Disease_stage8'] == 'Stage I']
    n_q_st12 = int((mu_st12['Final_classification'] == 'CNA_quiet').sum())
    n_q_st34 = int((mu_st34['Final_classification'] == 'CNA_quiet').sum())
    or_q_early, p_q_early = stats.fisher_exact([
        [n_q_st12, len(mu_st12) - n_q_st12],
        [n_q_st34, len(mu_st34) - n_q_st34],
    ])
    q_st1_sids = sorted(s2_seq144[s2_seq144['Sample'].isin(mu_st1['Sample']) & (s2_seq144['Final_classification'] == 'CNA_quiet')]['sid'])
    q_st12_sids = sorted(s2_seq144[s2_seq144['Sample'].isin(mu_st12['Sample']) & (s2_seq144['Final_classification'] == 'CNA_quiet')]['sid'])
    n_q_st1_ta = sum(1 for s in q_st1_sids if len(set(mu_rep[mu_rep.sid == s]['unit']) & tierA_set) > 0)
    n_q_st12_ta = sum(1 for s in q_st12_sids if len(set(mu_rep[mu_rep.sid == s]['unit']) & tierA_set) > 0)
    n_o_st1 = int((mu_st1['Final_classification'] == 'CNA_other').sum())
    n_o_st12 = int((mu_st12['Final_classification'] == 'CNA_other').sum())

    n_tcga_q_ta = sum(1 for s in q_tcga_sids if len(set(M_rep_all[M_rep_all.sid == s]['unit']) & tierA_set) > 0)
    n_tcga_o_ta = sum(1 for s in o_tcga_sids if len(set(M_rep_all[M_rep_all.sid == s]['unit']) & tierA_set) > 0)
    or_tcga_ta, p_tcga_ta = stats.fisher_exact([[n_tcga_q_ta, len(q_tcga_sids) - n_tcga_q_ta], [n_tcga_o_ta, len(o_tcga_sids) - n_tcga_o_ta]])

    print('\n--- External TERTp/CNA-quiet cohorts and AJCC stage validation ---')
    print(ext_val_df.round(4).to_string(index=False))
    print(f'Muijlwijk 2024 population tissue complementarity (Tier A SNV or somatic CNA): {n_mu_cna_other_all + n_mu_cna_quiet_ta}/{n_mu_screened} ({100*(n_mu_cna_other_all + n_mu_cna_quiet_ta)/n_mu_screened:.1f}%); CNA-quiet Tier A fold = {(n_mu_cna_quiet_ta/len(q_mu_sids))/(n_mu_cna_other_ta/len(o_mu_sids)):.2f}x, OR = {or_mu_ta:.2f}, P = {p_mu_ta:.4g}')
    print(f'Muijlwijk 2024 early AJCC8 Stage I-II CNA-quiet enrichment: {n_q_st12}/{len(mu_st12)} ({100*n_q_st12/len(mu_st12):.1f}%) vs Stage III-IV {n_q_st34}/{len(mu_st34)} ({100*n_q_st34/len(mu_st34):.1f}%), {(n_q_st12/len(mu_st12))/(n_q_st34/len(mu_st34)):.2f}-fold, OR = {or_q_early:.2f}, P = {p_q_early:.4g}')
    print(f'Muijlwijk 2024 census Stage I Tier A or CNA: {n_o_st1 + n_q_st1_ta}/{len(mu_st1)} ({100*(n_o_st1 + n_q_st1_ta)/len(mu_st1):.1f}%); Stage I-II: {n_o_st12 + n_q_st12_ta}/{len(mu_st12)} ({100*(n_o_st12 + n_q_st12_ta)/len(mu_st12):.1f}%)')
    print(f'TCGA HPV-neg tissue complementarity (coding Tier A or somatic CNA): {len(o_tcga_sids) + n_tcga_q_ta}/{len(all_tcga_cna_sids)} ({100*(len(o_tcga_sids) + n_tcga_q_ta)/len(all_tcga_cna_sids):.1f}%); CNA-quiet Tier A fold = {(n_tcga_q_ta/len(q_tcga_sids))/(n_tcga_o_ta/len(o_tcga_sids)):.2f}x, OR = {or_tcga_ta:.2f}, P = {p_tcga_ta:.4g}')

    # ---------- Vickers decision curve analysis and coupled two-step sequential triage ----------
    rinse_df = pd.read_csv('results/rinse_frontier.tsv', sep='\t')
    llr_sum = pd.read_csv('results/bayesian_llr_summary.tsv', sep='\t')
    rinse_k30 = rinse_df[(rinse_df.k == 30) & np.isclose(rinse_df.LoD, 0.0002)]


    def get_rinse_pair(panel_nm):
        rm = rinse_k30[(rinse_k30.panel == panel_nm) & (rinse_k30.cohort == 'MSK')].iloc[0]
        rt = rinse_k30[(rinse_k30.panel == panel_nm) & (rinse_k30.cohort == 'TCGA')].iloc[0]
        return float(rm.FP), float(rm.sens), float(rt.sens)


    def get_llr_pair(model_nm):
        re = llr_sum[llr_sum.model == model_nm].iloc[0]
        return float(re.FP), float(re.sens_MSK), float(re.sens_TCGA)


    dca_models = [
        ('Naive core-7', *get_rinse_pair('Naive core-7')),
        ('Background-aware Tier A', *get_rinse_pair('Background-aware Tier A')),
        ('Discrete VAF-gated (FP <= 1%)', *get_rinse_pair('Optimised (FP<=0.01; trained MSK)')),
        ('Discrete VAF-gated (FP <= 5%)', *get_rinse_pair('Optimised (FP<=0.05; trained MSK)')),
        ('Bayesian composite LLR (FP <= 1%)', *get_llr_pair('Bayesian composite LLR (VAF + context; FP <= 1%, trained MSK)')),
        ('Bayesian composite LLR (FP <= 5%)', *get_llr_pair('Bayesian composite LLR (VAF + context; FP <= 5%, trained MSK)')),
        ('Multimodal Bayesian LLR + lcWGS CNA (FP <= 5%)', *get_llr_pair('Multimodal Bayesian LLR + paired lcWGS CNA (total FP <= 5%, trained MSK)')),
    ]

    fp_c7, _, st_c7 = dca_models[0][1:]
    dca_rows = []
    for pi, setting_nm, pt_grid in [
        (0.01, 'High-risk screening clinic (prevalence 1.0%)', [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]),
        (0.05, 'Symptomatic mucosal referral clinic (prevalence 5.0%)', [0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]),
    ]:
        for pt in pt_grid:
            w = pt / (1.0 - pt)
            nb_all = pi - (1.0 - pi) * w
            nb_c7_t = pi * st_c7 - (1.0 - pi) * fp_c7 * w
            dca_rows.append(dict(
                clinical_setting=setting_nm, prevalence=pi, threshold_prob_pt=pt, model='Treat all (biopsy everyone)',
                FP=1.0, sens_MSK=1.0, sens_TCGA=1.0,
                NB_MSK_per_1000=1000.0 * nb_all, NB_TCGA_per_1000=1000.0 * nb_all,
                sNB_MSK=nb_all / pi, sNB_TCGA=nb_all / pi,
                biopsies_avoided_vs_all_TCGA=0.0, biopsies_avoided_vs_core7_TCGA=1000.0 * (nb_all - nb_c7_t) / w,
            ))
            for m_nm, fp_v, sm_v, st_v in dca_models:
                nb_m = pi * sm_v - (1.0 - pi) * fp_v * w
                nb_t = pi * st_v - (1.0 - pi) * fp_v * w
                dca_rows.append(dict(
                    clinical_setting=setting_nm, prevalence=pi, threshold_prob_pt=pt, model=m_nm,
                    FP=fp_v, sens_MSK=sm_v, sens_TCGA=st_v,
                    NB_MSK_per_1000=1000.0 * nb_m, NB_TCGA_per_1000=1000.0 * nb_t,
                    sNB_MSK=nb_m / pi, sNB_TCGA=nb_t / pi,
                    biopsies_avoided_vs_all_TCGA=1000.0 * (nb_t - nb_all) / w,
                    biopsies_avoided_vs_core7_TCGA=1000.0 * (nb_t - nb_c7_t) / w,
                ))
    dca_df = pd.DataFrame(dca_rows)
    dca_df.to_csv('results/decision_curve_analysis.tsv', sep='\t', index=False)

    # Coupled 30-patch Poisson-thinned Monte Carlo + patient-genotype coupled two-step sequential clinical triage
    fp_brush_cna_jeffreys = 0.5 / 235.0  # Jeffreys posterior mean on 0/234 Poell 2023 + Berger 2026 non-cancer brushes
    fp_brush_cna_cp95 = float(stats.beta.ppf(0.975, 1, 234))  # Two-sided 95% Clopper-Pearson upper bound on 0/234
    rng_triage = np.random.default_rng(144)
    n_mc_triage = 500000
    sc_rinse_triage, p1_max_ta_vaf = simulate_null_llr(
        allu, ratio_M, d_lam_true, v_grid, normal_tri_probs_by_u, ctx_M, rng_triage,
        n_mc=n_mc_triage, patch1_units=tierA_set, k_eff=k_rinse,
    )
    rinse_cna_fp_triage = rng_triage.random(n_mc_triage) < 0.005
    brush_cna_fp_triage = rng_triage.random(n_mc_triage) < fp_brush_cna_jeffreys
    brush_cna_fp_cp95 = np.random.default_rng(60).random(n_mc_triage) < fp_brush_cna_cp95


    sc_mu_q_std, _ = score_tumour_matrix(q_mu_sids, mu_rep, sig_std)
    sc_mu_o_std, _ = score_tumour_matrix(o_mu_sids, mu_rep, sig_std)
    w_mu_q_all = float((s2_screened['Final_classification'] == 'CNA_quiet').mean())
    w_mu_o_all = 1.0 - w_mu_q_all


    def coupled_two_step_sens(sids, sc_mat, fv, mut_df, step1_mode, cna_map=None, c_brush=0.95):
        sub_df = mut_df[mut_df.sid.isin(sids)]
        ta_sids = set(sub_df[sub_df.unit.isin(tierA_set)]['sid'])
        cna_rinse = (2.0 * fv >= 0.005).astype(float)  # tumour DNA fraction TF = 2 * fv >= 0.5%
        tot_s = []
        for idx_s, sid in enumerate(sids):
            sc = sc_mat[idx_s]
            has_ta = sid in ta_sids
            p_cna = cna_map[sid] if (cna_map is not None and sid in cna_map) else 0.78
            if step1_mode == 'b1':
                s1_pos = float((sc > thr_ref_1) @ pz_std)
                s1_neg = s1_pos
            elif step1_mode == 'b5':
                s1_pos = float((sc > thr_ref_5) @ pz_std)
                s1_neg = s1_pos
            else:
                s1_pos = float((1.0 - (1.0 - (sc > thr_ref_4p5).astype(float)) * (1.0 - cna_rinse)) @ pz_std)
                s1_neg = float((sc > thr_ref_4p5) @ pz_std)
            s_joint = p_cna * s1_pos * c_brush + (1.0 - p_cna) * s1_neg * (c_brush if has_ta else 0.0)
            tot_s.append(s_joint)
        return float(np.mean(tot_s))


    triage_rows = []
    for brush_vaf, c_brush_val, b_cna_arr, brush_lbl in [
        (0.025, 0.95, brush_cna_fp_triage, 'Focal brush Tier A (>=2.5% VAF, Poell clinical threshold) or lcWGS CNA'),
        (0.010, 0.95, brush_cna_fp_triage, 'Focal brush Tier A (>=1.0% VAF) or lcWGS CNA'),
        (0.025, 26.0 / 31.0, brush_cna_fp_triage, 'Focal brush Tier A (>=2.5% VAF) or lcWGS CNA (Poell 83.9% keratotic leukoplakia capture check)'),
        (0.025, 0.95, brush_cna_fp_cp95, 'Focal brush Tier A (>=2.5% VAF) or lcWGS CNA (95% CI upper-bound brush CNA FP = 1.56% check)'),
    ]:
        step2_pos_triage = (p1_max_ta_vaf >= brush_vaf) | b_cna_arr
        is_check_row = (c_brush_val < 0.90) or ('95% CI upper-bound' in brush_lbl)
        for m_code, step1_nm, step1_pos_triage, (fp1_ref, s1_M, s1_T) in [
            ('b1', 'Bayesian composite LLR rinse (FP <= 1%)', sc_rinse_triage > thr_ref_1, get_llr_pair('Bayesian composite LLR (VAF + context; FP <= 1%, trained MSK)')),
            ('b5', 'Bayesian composite LLR rinse (FP <= 5%)', sc_rinse_triage > thr_ref_5, get_llr_pair('Bayesian composite LLR (VAF + context; FP <= 5%, trained MSK)')),
            ('mm5', 'Multimodal Bayesian LLR + lcWGS CNA rinse (FP <= 5%)', (sc_rinse_triage > thr_ref_4p5) | rinse_cna_fp_triage, get_llr_pair('Multimodal Bayesian LLR + paired lcWGS CNA (total FP <= 5%, trained MSK)')),
        ]:
            if is_check_row and m_code == 'b5':
                continue
            fp_joint = float((step1_pos_triage & step2_pos_triage).mean())
            s_joint_M = coupled_two_step_sens(oralM, sc_M_std, fv_std, M_rep_all, m_code, cna_map=None, c_brush=c_brush_val)
            s_joint_T = coupled_two_step_sens(oralT, sc_T_std, fv_std, M_rep_all, m_code, cna_map=tcga_cna_map, c_brush=c_brush_val)
            s_joint_Mu = (
                w_mu_q_all * coupled_two_step_sens(q_mu_sids, sc_mu_q_std, fv_std, mu_rep, m_code, cna_map=mu_cna_map, c_brush=c_brush_val)
                + w_mu_o_all * coupled_two_step_sens(o_mu_sids, sc_mu_o_std, fv_std, mu_rep, m_code, cna_map=mu_cna_map, c_brush=c_brush_val)
            )
            triage_row = dict(
                step1_rinse_rule=step1_nm,
                step2_reflex_brush_rule=brush_lbl,
                step1_FP=fp1_ref,
                noncancer_discharged_at_step1=1.0 - fp1_ref,
                joint_pathway_FP=fp_joint,
                joint_pathway_specificity=1.0 - fp_joint,
                joint_sens_MSK=s_joint_M,
                joint_sens_TCGA=s_joint_T,
                joint_sens_Muijlwijk802_IPW=s_joint_Mu,
            )
            for pi, tag in [(0.003, 'prev_0p3pct'), (0.01, 'prev_1pct'), (0.05, 'prev_5pct')]:
                ppv1_M = (pi * s1_M) / (pi * s1_M + (1.0 - pi) * fp1_ref)
                ppv2_M = (pi * s_joint_M) / (pi * s_joint_M + (1.0 - pi) * fp_joint)
                ppv2_T = (pi * s_joint_T) / (pi * s_joint_T + (1.0 - pi) * fp_joint)
                ppv2_Mu = (pi * s_joint_Mu) / (pi * s_joint_Mu + (1.0 - pi) * fp_joint)
                triage_row[f'step1_PPV_MSK_{tag}'] = ppv1_M
                triage_row[f'joint_PPV_MSK_{tag}'] = ppv2_M
                triage_row[f'joint_PPV_TCGA_{tag}'] = ppv2_T
                triage_row[f'joint_PPV_Muijlwijk802_{tag}'] = ppv2_Mu
                triage_row[f'joint_NNB_MSK_{tag}'] = 1.0 / ppv2_M
                triage_row[f'joint_NNB_Muijlwijk802_{tag}'] = 1.0 / ppv2_Mu
            triage_rows.append(triage_row)

    triage_df = pd.DataFrame(triage_rows)
    triage_df.to_csv('results/two_step_sequential_pathway.tsv', sep='\t', index=False)
    print('\n--- Coupled two-step sequential clinical triage ---')
    print(triage_df.round(4).to_string(index=False))

    # ---------- Shapiro-Wilk normality and cross-ancestry correlation summary ----------
    def summarise_corr_pair(df, uk_col, jp_col, src_file, positive_only=False):
        raw_x = df[uk_col].to_numpy(dtype=float)
        raw_y = df[jp_col].to_numpy(dtype=float)
        spear = stats.spearmanr(raw_x, raw_y)
        mask = ((raw_x > 0) & (raw_y > 0)) if positive_only else np.ones(len(df), dtype=bool)
        lx, ly = np.log10(raw_x[mask]), np.log10(raw_y[mask])
        sw_x = stats.shapiro(lx)
        sw_y = stats.shapiro(ly)
        pear = stats.pearsonr(lx, ly)
        return {
            'source_file': src_file,
            'n_genes_total': int(len(df)),
            'n_genes_positive_pair': int(mask.sum()),
            'shapiro_log10_uk_W': round(float(sw_x.statistic), 4),
            'shapiro_log10_uk_P': round(float(sw_x.pvalue), 6),
            'shapiro_log10_japan_W': round(float(sw_y.statistic), 4),
            'shapiro_log10_japan_P': round(float(sw_y.pvalue), 6),
            'both_normal_p_ge_0p05': bool(sw_x.pvalue >= 0.05 and sw_y.pvalue >= 0.05),
            'pearson_log10_r': round(float(pear.statistic), 4),
            'pearson_log10_P': float(f'{pear.pvalue:.4e}'),
            'spearman_rho': round(float(spear.statistic), 4),
            'spearman_P': float(f'{spear.pvalue:.4e}') if spear.pvalue < 1e-3 else round(float(spear.pvalue), 6),
        }


    yok_corr = pd.read_csv('results/yokoyama_gene_validation.tsv', sep='\t')
    norm_corr_summary = {
        'yokoyama_clones_ge0p16': summarise_corr_pair(
            yok_corr, 'lawson_ge0.16', 'per_swab', 'results/yokoyama_gene_validation.tsv',
        ),
        'cross_ancestry_wnon': summarise_corr_pair(
            dnds_df, 'oral_UK_wnon', 'oral_Japan_wnon', 'results/cross_ancestry_dnds.tsv', positive_only=True,
        ),
        'cross_ancestry_wmis': summarise_corr_pair(
            dnds_df, 'oral_UK_wmis', 'oral_Japan_wmis', 'results/cross_ancestry_dnds.tsv', positive_only=True,
        ),
    }
    with open('results/normality_and_correlations.json', 'w', encoding='utf-8') as fh_norm:
        json.dump(norm_corr_summary, fh_norm, indent=2)
        fh_norm.write('\n')


def export_reference_unit_rates(out_path='scripts/reference_unit_rates.tsv'):
    """Export precomputed marker-unit rates, motif Bayes factors, dispersion bounds, and OSCC hit indices
    used by the standalone command-line calculator scripts/oscc_panel_calculator.py."""
    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    unit_lr_df = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)
    panels_def = json.load(open('results/panels.json', encoding='utf-8'))
    yok_meta = json.load(open('results/yokoyama_summary.json', encoding='utf-8'))
    site_mrd = pd.read_csv('results/mrd_site_coincidence.tsv', sep='\t')
    allu = sorted(unit_lr_df.index)

    L_base = unit_lambda(n, units=allu, grid=GRID)
    mol_base = unit_molec(n, allu)
    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oral_all = sorted(set(oralM) | set(oralT))
    prev_df, _ = platform_unit_prevalence(M, S, allu)
    TUm = list(tumour_units(M, oralM))
    TUt = list(tumour_units(M, oralT))

    bed3 = pd.read_excel('data/lawson/sp/MOESM3.xlsx', sheet_name='Chromosome coordinates', header=1)
    bait_bp = float((pd.to_numeric(bed3['end']) - pd.to_numeric(bed3['start'])).sum())
    mu_neutral_site = (len(n) / (DX_TOTAL_ORAL * bait_bp)) / 3.0
    nb_r_hi = float(yok_meta['nb_r_covariate_adj'])
    nb_r_lo = float(yok_meta['nb_r_254_zero_bound'])

    m5_blood = pd.read_excel('data/lawson/sp/MOESM5.xlsx', sheet_name='dNdScv_output_blood')
    m5_blood['gene_clean'] = m5_blood['gene_name'].replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
    m5_b = m5_blood[m5_blood['gene_clean'] != 'CDKN2A_ARF'].set_index('gene_clean')

    tx = json.load(open('data/lawson/tx.json', encoding='utf-8'))
    resolve_cancer_tri, _ = build_tri_resolver(tx, n)
    n_rep, _ = extract_normal_tri_probs(n)
    n_rep['mgrp'] = n_rep['tri_key'].map(mut_motif_group)

    M_rep_all = M[M.sid.isin(set(oral_all)) & M.reportable].copy()
    M_rep_all['tri_key'] = [resolve_cancer_tri(r_m) for _, r_m in M_rep_all.iterrows()]
    M_rep_all['mgrp'] = M_rep_all['tri_key'].map(mut_motif_group)
    ctx_bf_msk = _shared_ctx_bf(M_rep_all[M_rep_all.sid.isin(set(oralM))], n_rep, prior_w=8.0)
    ctx_bf_atlas = _shared_ctx_bf(M_rep_all, n_rep, prior_w=8.0)

    site_mrd['mu_ge'] = site_mrd['mutant_molecules'] / site_mrd['dx_eff']
    top_by_gene = site_mrd.sort_values('mu_ge', ascending=False).groupby('gene').first()
    core7_set = set(panels_def['Naive core-7'])

    motif_order = [
        ('APOBEC', 'APOBEC (TCW>T/G)'),
        ('CpG', 'Aging CpG>TpG (NCG>T)'),
        ('CtoA', 'C>A transversion'),
        ('Other', 'Other SNV'),
        ('Indel', 'Indel_or_MNV'),
    ]

    rows = []
    for u in allu:
        g_u, cls_u = u.split(':', 1)
        val_b = 0.0
        if cls_u != 'promoter' and g_u in m5_b.index:
            rb = m5_b.loc[g_u]
            if cls_u == 'trunc':
                val_b = 1000.0 * float(rb['n_non'] + rb['n_spl'] + rb['n_ind']) / DX_TOTAL_BLOOD
            elif cls_u == 'mis':
                val_b = 1000.0 * float(rb['n_mis']) / DX_TOTAL_BLOOD
            elif cls_u == 'hotspot':
                n_g_mis = len(n[(n.gene == g_u) & n.impact.isin(['Missense', 'Inframe_indel'])])
                n_g_hs = len(n[(n.gene == g_u) & (n.unit == u)])
                val_b = 1000.0 * (float(rb['n_mis']) * (n_g_hs / max(n_g_mis, 1))) / DX_TOTAL_BLOOD

        sub_nu = n_rep[n_rep.unit == u]
        vc_m = sub_nu['mgrp'].value_counts(normalize=True) if len(sub_nu) else pd.Series(dtype=float)
        msk_idx = ';'.join(str(i) for i, us in enumerate(TUm) if u in us)
        tcga_idx = ';'.join(str(i) for i, us in enumerate(TUt) if u in us)

        top_snv_lbl = str(top_by_gene.loc[g_u, 'site']) if g_u in top_by_gene.index else ''
        top_snv_mu = float(top_by_gene.loc[g_u, 'mu_ge']) if g_u in top_by_gene.index else 0.0

        rec = {
            'unit': u,
            'tier': str(unit_lr_df.loc[u, 'tier']),
            'in_core7': 1 if u in core7_set else 0,
            'prev': float(unit_lr_df.loc[u, 'prev']),
            'prev_MSK': np.nan if pd.isna(prev_df.loc[u, 'prev_MSK']) else float(prev_df.loc[u, 'prev_MSK']),
            'prev_TCGA': np.nan if pd.isna(prev_df.loc[u, 'prev_TCGA']) else float(prev_df.loc[u, 'prev_TCGA']),
            'mol_per_ge': float(mol_base.loc[u]),
            'blood_rep_per_1000ge': val_b,
        }
        for g_col in GRID:
            rec[f'lam_{g_col:g}'] = float(L_base.loc[u, g_col])
        for short_k, grp_nm in motif_order:
            rec[f'norm_p_{short_k}'] = float(vc_m.get(grp_nm, 0.0))
        for short_k, grp_nm in motif_order:
            rec[f'bf_atlas_{short_k}'] = float(ctx_bf_atlas.get((g_u, grp_nm), 1.0))
        for short_k, grp_nm in motif_order:
            rec[f'bf_msk_{short_k}'] = float(ctx_bf_msk.get((g_u, grp_nm), 1.0))
        rec['top_oscc_snv'] = top_snv_lbl
        rec['top_snv_mol_per_ge'] = top_snv_mu
        rec['mu_neutral_site'] = mu_neutral_site
        rec['nb_r_hi'] = nb_r_hi
        rec['nb_r_lo'] = nb_r_lo
        rec['n_msk_total'] = len(TUm)
        rec['n_tcga_total'] = len(TUt)
        rec['msk_case_idx'] = msk_idx
        rec['tcga_case_idx'] = tcga_idx
        rows.append(rec)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, sep='\t', index=False)


def main():
    run_clinical_translation_and_ch()
    if os.path.isdir('scripts'):
        export_reference_unit_rates()


if __name__ == '__main__':
    main()
