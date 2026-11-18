# Shared-frailty calibration, cross-ancestry selection, and peripheral-blood CH saliva admixture
import sys
sys.path.insert(0, 'scripts/lib')
import json
import numpy as np
import pandas as pd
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


def main():
    run_clinical_translation_and_ch()


if __name__ == '__main__':
    main()
