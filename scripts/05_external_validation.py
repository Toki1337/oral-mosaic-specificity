# Published non-cancer oral control benchmarks, censored salivary shedding MLE, sensitivity suite, and clinical discordance
import sys
sys.path.insert(0, 'scripts/lib')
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
    lam_interp,
    lam_table,
    optimise,
    platform_unit_prevalence,
    tumour_units,
    unit_lambda,
    unit_molec,
)
from scipy.optimize import minimize


def validate_published_controls():
    pd.set_option('display.width', 250)
    n = pd.read_pickle('work/normal_cls.pkl')
    n['gene_ns'] = np.where(n.nonsyn, n.gene, None)
    Lg = lam_table(n, by='gene_ns', grid=tuple(GRID))
    mol_g = n[n.nonsyn].groupby('gene').times_called.sum() / DX_TOTAL_ORAL


    def lam_set(genes, t, k):
        tot = 0.0
        for g in genes:
            if g in Lg.index:
                val = k * lam_interp(Lg.loc[g], k * t, GRID)
                if k > 1:
                    val = min(val, Lg.loc[g, t] if t in Lg.columns else lam_interp(Lg.loc[g], t, GRID))
                    if g in mol_g.index:
                        val = min(val, float(mol_g.loc[g]) / t)
                tot += val
        return tot


    def cp(x, nn):
        lo = stats.beta.ppf(0.025, x, nn - x + 1) if x > 0 else 0.0
        hi = stats.beta.ppf(0.975, x + 1, nn - x) if x < nn else 1.0
        return lo, hi


    studies = [
        ('Berger 2026 (brush)', 'brush, TP53 amplicon, older non-FA controls (per brush sample; 20 donors)', ['TP53'], 0.01, (1,), 1, 113, True),
        ('Berger 2026 (saliva)', 'saliva, TP53 amplicon, older non-FA controls (per donor)', ['TP53'], 0.01, (30,), 0, 17, True),
        ('Poell 2023', 'brush, 12-gene panel (incl. PTEN), healthy controls median age 70', ['TP53', 'CDKN2A', 'AJUBA', 'KMT2D', 'FBXW7', 'NSD1', 'NOTCH1', 'PIK3CA', 'PTEN', 'HRAS', 'CASP8', 'FAT1'], 0.025, (1,), 0, 29, True),
        ('Perdomo 2017', 'combined brush+rinse pellet, TP53 amplicon, non-cancer controls', ['TP53'], 0.001, (10, 30, 50), 3, 49, True),
        ('Shanmugam 2021 (confirmed)', 'oral rinse, 7-gene UMI panel, never-user controls (reproducible duplicate)', ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'], 0.001, (10, 30, 50), 0, 11, True),
        ('Shanmugam 2021 (>=0.1%, 1 rep)', 'oral rinse, 7-gene UMI panel, never-user controls (single replicate)', ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'], 0.001, (10, 30, 50), 2, 11, False),
        ('Shanmugam 2021 (>0.2%, 1 rep)', 'oral rinse, 7-gene UMI panel, never-user controls (single replicate >0.2%)', ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'], 0.002, (10, 30, 50), 1, 11, False),
    ]

    rows = []
    for nm, desc, genes, t, ks, x, nn, prim in studies:
        lo, hi = cp(x, nn)
        for k in ks:
            lam = lam_set(genes, t, k)
            p = 1 - np.exp(-lam)
            role = 'Direct focal brush check (k=1)' if k == 1 else 'Whole-mouth effective dilution k calibration/check'
            rows.append(dict(
                study=nm, setting=desc, role=role, LoD=t, effective_dilution_k=k, primary_comparison=prim,
                predicted_positive=p, observed=f'{x}/{nn}', obs_rate=x / nn,
                obs_lo=lo, obs_hi=hi, within_CI=(lo <= p <= hi),
                binom_p=stats.binomtest(x, nn, min(max(p, 1e-9), 1 - 1e-9)).pvalue,
            ))
    V = pd.DataFrame(rows)
    V.to_csv('results/control_positivity.tsv', sep='\t', index=False)
    print(V.round(4).to_string())

    # Joint binomial profile likelihood for effective dilution factor k across non-cancer saliva/rinse controls
    def binom_ll_k(k_val, shan_x):
        pts = [
            (['TP53'], 0.01, 0, 17),
            (['TP53'], 0.001, 3, 49),
            (['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'], 0.001, shan_x, 11),
        ]
        ll = 0.0
        for gs, t_cut, x_obs, n_tot in pts:
            p_val = min(max(1.0 - np.exp(-lam_set(gs, t_cut, k_val)), 1e-12), 1.0 - 1e-12)
            ll += stats.binom.logpmf(x_obs, n_tot, p_val)
        return float(ll)

    k_grid = np.arange(1, 501)
    prof_rows = []
    for endpoint_lbl, shan_x in [('Single-replicate Shanmugam endpoint (2/11)', 2), ('Duplicate-confirmed Shanmugam endpoint (0/11)', 0)]:
        lls = np.array([binom_ll_k(float(kv), shan_x) for kv in k_grid])
        idx_max = int(np.argmax(lls))
        k_mle = int(k_grid[idx_max])
        ll_max = float(lls[idx_max])
        in_ci = k_grid[2.0 * (ll_max - lls) <= 3.8414588]
        k_lo, k_hi = int(in_ci.min()), int(in_ci.max())
        dll_k1 = float(lls[0] - ll_max)
        dll_k10 = float(lls[9] - ll_max)
        p_lrt_k10 = float(stats.chi2.sf(-2.0 * dll_k10, df=1))
        prof_rows.append(dict(
            control_likelihood_set=endpoint_lbl,
            k_MLE=k_mle,
            k_95CI_lo=k_lo,
            k_95CI_hi=k_hi,
            delta_loglik_k1=round(dll_k1, 2),
            delta_loglik_k10=round(dll_k10, 2),
            lrt_p_reject_k10=p_lrt_k10,
        ))
    k_prof_df = pd.DataFrame(prof_rows)
    k_prof_df.to_csv('results/dilution_k_profile.tsv', sep='\t', index=False)
    print('\n--- Effective dilution k profile likelihood ---')
    print(k_prof_df.to_string(index=False))

    # Published OSCC saliva and oral-rinse sensitivity benchmarks
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oral_sids = sorted(set(oralM) | set(oralT))
    sig_wang = Signal(0.0065, 1.90)

    # Multi-cohort censored lognormal MLE across 228 OSCC cases (Cui 11 + Ahmed 11 + Shanmugam 106 + Xi 100)
    cui = pd.read_csv('data/ext_assays/cui2021/saliva_maf.tsv', sep='\t')
    cui_t1 = cui[cui.source.str.contains('timepoint T1') & (cui.MAF_tumour.astype(str) != 'ND') & cui.MAF_tumour.notna()].copy()
    cui_t1['sal_pct'] = pd.to_numeric(cui_t1.MAF_saliva, errors='coerce')
    cui_pt_max = cui_t1.groupby('patient')['sal_pct'].max()
    # Left-censor pre-surgical OSCC cases without detected tumour-confirmed saliva variants at 0.1% LoD
    all_cui_pts = sorted(cui[cui.source.str.contains('timepoint T1')].patient.unique())
    cui_obs = [(float(cui_pt_max.get(p, np.nan)) / 100.0 if pd.notna(cui_pt_max.get(p, np.nan)) else None, 0.001) for p in all_cui_pts]

    ahm = pd.read_csv('data/ext_assays/ahmed2024/saliva_maf.tsv', sep='\t')
    ahm_valid = ahm[ahm.gene.notna()].copy()
    ahm_valid['sal_pct'] = pd.to_numeric(ahm_valid.MAF_saliva, errors='coerce')
    ahm_obs = []
    for pid, grp in ahm_valid.groupby('patient'):
        mx = grp['sal_pct'].max()
        if pd.notna(mx):
            ahm_obs.append((float(mx) / 100.0, 0.004))
        else:
            raw_str = ' '.join(grp['MAF_saliva'].astype(str))
            lod_c = 0.002 if '<0.2' in raw_str else 0.004
            ahm_obs.append((None, lod_c))

    quant_cens_obs = cui_obs + ahm_obs

    def neg_ll_shedding(params, include_binom=True):
        mu_ln, log_sig = params
        sg = np.exp(log_sig)
        ll = 0.0
        for val, lod_c in quant_cens_obs:
            if val is not None and val > 0:
                ll += stats.norm.logpdf(np.log(val), loc=mu_ln, scale=sg)
            else:
                ll += stats.norm.logcdf(np.log(lod_c), loc=mu_ln, scale=sg)
        if include_binom:
            for x_b, n_b, lod_b in [(99, 106, 0.001), (89, 100, 0.001)]:
                p_det = min(max(1.0 - stats.norm.cdf((np.log(lod_b) - mu_ln) / sg), 1e-12), 1.0 - 1e-12)
                ll += stats.binom.logpmf(x_b, n_b, p_det)
        return -float(ll)

    res_22 = minimize(neg_ll_shedding, [np.log(0.008), np.log(1.7)], args=(False,), method='Nelder-Mead')
    res_228 = minimize(neg_ll_shedding, [np.log(0.009), np.log(1.7)], args=(True,), method='Nelder-Mead')
    med_22, sig_22 = float(np.exp(res_22.x[0])), float(np.exp(res_22.x[1]))
    med_228, sig_228 = float(np.exp(res_228.x[0])), float(np.exp(res_228.x[1]))

    # Profile-likelihood 95% CI on median VAF for 228-case pooled model
    ll_best_228 = -res_228.fun
    med_scan = np.geomspace(0.003, 0.030, 160)
    prof_med_ok = []
    for m_try in med_scan:
        r_sub = minimize(lambda ls: neg_ll_shedding([np.log(m_try), ls[0]], True), [np.log(sig_228)], method='Nelder-Mead')
        if 2.0 * (ll_best_228 - (-r_sub.fun)) <= 3.8414588:
            prof_med_ok.append(float(m_try))
    med_228_lo, med_228_hi = min(prof_med_ok), max(prof_med_ok)

    sig_pooled = Signal(med_228, sig_228)
    # Evaluate MSK/TCGA k=30, LoD=0.02%, FP<=5% under pooled 228-case MLE
    unit_lr_df = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)
    allu = sorted(unit_lr_df.index)
    L_u = unit_lambda(n, units=allu, grid=GRID)
    mol_u = unit_molec(n, allu)
    RG = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    Lk30 = dilute(L_u, 30, grid=RG, mol=mol_u)
    TUm = list(tumour_units(M, oralM))
    TUt = list(tumour_units(M, oralT))
    cand_M = [u for u in allu if unit_lr_df.loc[u, 'prev_MSK'] >= 0.02]
    tau_pool = optimise((Lk30 + 0.5 / N_ORAL).loc[cand_M], TUm, sig_pooled, 0.0002, 0.05, grid=RG)
    sM_pool, fp_pool, _, _, jM_pool = evaluate(tau_pool, Lk30, TUm, sig_pooled)
    sT_pool, _, _, _, jT_pool = evaluate(tau_pool, Lk30, TUt, sig_pooled)

    shed_mle_df = pd.DataFrame([
        dict(model='Wang 2015 baseline (oral-cavity saliva Safe-SeqS, n=46)', n_cases=46, median_VAF_pct=0.65, median_95CI_lo_pct=np.nan, median_95CI_hi_pct=np.nan, sigma_ln=1.90, S_at_0p1pct=sig_wang.S(0.001), MSK_opt5_sens=np.nan, TCGA_opt5_sens=np.nan),
        dict(model='Individual-patient censored MLE (Cui + Ahmed, n=22)', n_cases=22, median_VAF_pct=100 * med_22, median_95CI_lo_pct=np.nan, median_95CI_hi_pct=np.nan, sigma_ln=sig_22, S_at_0p1pct=Signal(med_22, sig_22).S(0.001), MSK_opt5_sens=np.nan, TCGA_opt5_sens=np.nan),
        dict(model='Pooled multi-cohort censored MLE (Cui + Ahmed + Shanmugam + Xi, n=228)', n_cases=228, median_VAF_pct=100 * med_228, median_95CI_lo_pct=100 * med_228_lo, median_95CI_hi_pct=100 * med_228_hi, sigma_ln=sig_228, S_at_0p1pct=sig_pooled.S(0.001), MSK_opt5_sens=sM_pool, TCGA_opt5_sens=sT_pool),
    ])
    shed_mle_df.to_csv('results/pooled_shedding_mle.tsv', sep='\t', index=False)
    print('\n--- Pooled multi-cohort censored shedding MLE ---')
    print(shed_mle_df.round(4).to_string(index=False))

    sens_rows = []
    for study_nm, mode, spec, genes_desc, lod, x, nn in [
        ('Shanmugam 2021', 'Tumour-informed', 'Oral rinse (7-gene UMI)', 'Matched tumour variant(s)', 0.001, 99, 106),
        ('Xi 2023', 'Tumour-informed', 'Oral rinse (42-gene capture)', 'Matched tumour variant(s)', 0.001, 89, 100),
        ('Cui 2021', 'Tumour-informed', 'Pre-surgery saliva cfDNA', 'Tumour-confirmed WES variant(s) (excl. 2 discordant-only cases)', 0.001, 8, 11),
        ('Ahmed 2024', 'Tumour-informed', 'Pre-surgery whole saliva', 'Matched tumour variant(s) (lowest call 0.4%)', 0.004, 9, 11),
        ('Perdomo 2017 (mixed HNSCC)', 'Tumour-informed', 'Oral rinse (duplicate TP53 amplicon)', 'Clonal tumour TP53 (>=10% tumour VAF, 2-library concordance)', 0.001, 4, 20),
    ]:
        lo, hi = cp(x, nn)
        pred_s = sig_wang.S(lod)
        sens_rows.append(dict(
            study=study_nm,
            assay_mode=mode,
            specimen_and_panel=spec,
            target_scope=genes_desc,
            effective_cutoff_VAF=lod,
            observed_detected=f'{x}/{nn}',
            observed_rate=x / nn,
            obs_95CI_lo=lo,
            obs_95CI_hi=hi,
            model_predicted_S=pred_s,
            pooled_MLE_predicted_S=sig_pooled.S(lod),
            model_predicted_raw_pos=np.nan,
        ))

    for study_nm, spec, genes, lod, x, nn in [
        ('Shanmugam 2021', 'Oral rinse (7-gene UMI, k=30)', ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'], 0.001, 116, 121),
        ('Cui 2021 (unverified saliva)', 'Pre-surgery saliva cfDNA (71-gene panel; 10 full-exon drivers in atlas)', ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8', 'AJUBA', 'FBXW7', 'NSD1'], 0.001, 10, 11),
        ('Perdomo 2017 (oral cavity)', 'Oral rinse (TP53 duplicate amplicon, k=30)', ['TP53'], 0.001, 6, 13),
    ]:
        lo, hi = cp(x, nn)
        lam_r = lam_set(genes, lod, 30)
        fp_r = 1.0 - np.exp(-lam_r)
        cov = M[M.sid.isin(oral_sids) & (M.nonsyn | (M.impact == 'Promoter_hotspot')) & M.gene.isin(genes)].sid.nunique() / len(oral_sids)
        s_pred = cov * sig_wang.S(lod)
        raw_pos = s_pred + fp_r * (1.0 - s_pred)
        sens_rows.append(dict(
            study=study_nm,
            assay_mode='Tumour-agnostic',
            specimen_and_panel=spec,
            target_scope=f'{len(genes)}-gene nonsynonymous overlap',
            effective_cutoff_VAF=lod,
            observed_detected=f'{x}/{nn}',
            observed_rate=x / nn,
            obs_95CI_lo=lo,
            obs_95CI_hi=hi,
            model_predicted_S=s_pred,
            pooled_MLE_predicted_S=cov * sig_pooled.S(lod),
            model_predicted_raw_pos=raw_pos,
        ))

    shed_bench_df = pd.DataFrame(sens_rows)
    shed_bench_df.to_csv('results/cancer_sensitivity_validation.tsv', sep='\t', index=False)
    print('\n--- Published OSCC saliva/rinse sensitivity benchmarks ---')
    print(shed_bench_df.round(4).to_string())

    # Retrospective healthy-control false-positive recalibration for published studies lacking healthy controls (k=30)
    oncomine_52 = [
        'AKT1', 'ALK', 'APC', 'AR', 'ARAF', 'BRAF', 'CCND1', 'CCND2', 'CCND3', 'CDK4', 'CDK6', 'CHEK2', 'CTNNB1', 'DDR2',
        'EGFR', 'ERBB2', 'ERBB3', 'ESR1', 'FBXW7', 'FGFR1', 'FGFR2', 'FGFR3', 'FGFR4', 'FLT3', 'GNA11', 'GNAQ', 'GNAS',
        'HRAS', 'IDH1', 'IDH2', 'KIT', 'KRAS', 'MAP2K1', 'MAP2K2', 'MET', 'MTOR', 'MYC', 'NFE2L2', 'NRAS', 'NTRK1', 'NTRK3',
        'PDGFRA', 'PIK3CA', 'PTEN', 'RAF1', 'RET', 'ROS1', 'SF3B1', 'SMAD4', 'SMO', 'SRC', 'TP53',
    ]
    cui_full_12 = ['AJUBA', 'CASP8', 'CDKN2A', 'FAT1', 'FBXW7', 'HRAS', 'KMT2D', 'NOTCH1', 'NRAS', 'NSD1', 'PIK3CA', 'TP53']
    chen_7 = ['TP53', 'TERT', 'IKZF1', 'EP300', 'MYC', 'EGFR', 'PIK3CA']
    wang_panel_7 = ['TP53', 'PIK3CA', 'NOTCH1', 'CDKN2A', 'FBXW7', 'HRAS', 'NRAS']

    unctrl_specs = [
        ('Dal Secco 2024', 'Saliva cfDNA (Oncomine 52-gene hotspot + TP53)', oncomine_52, 0.001, False, False),
        ('Errazquin 2023', 'Oral rinse gDNA (Oncomine 52-gene; median LoD 0.077%)', oncomine_52, 0.00077, False, False),
        ('Xi 2023', 'Oral rinse gDNA (38-gene capture; core HNSCC overlap)', cui_full_12, 0.001, False, False),
        ('Cui 2021', 'Saliva cfDNA (71-gene capture; 12 full-exon drivers)', cui_full_12, 0.001, False, False),
        ('Chen 2025 (7-gene recurrence subset)', 'Oral rinse cfDNA (TP53/TERT/PIK3CA/EP300/MYC/EGFR/IKZF1)', chen_7, 0.0005, True, False),
        ('Chen 2025 (274-gene panel overlap)', 'Oral rinse cfDNA (tumour-agnostic benchmark across 274-gene overlap at 0.05% LoD)', sorted(set(Lg.index)), 0.0005, True, False),
        ('Wang 2015 (proposed tumour-agnostic panel)', 'Whole saliva Safe-SeqS (~3,000 GE single-molecule regime)', wang_panel_7, 0.0001, False, True),
    ]
    unctrl_rows = []
    for st_nm, sp_desc, g_list, lod_v, inc_tert, is_sm in unctrl_specs:
        us = [u for u in allu if u.split(':')[0] in set(g_list) and (inc_tert or u != 'TERT:promoter')]
        if is_sm:
            fp_rep = 1.0 - np.exp(-3000.0 * float(mol_u.reindex(us).sum()))
            fp_ns = 1.0 - np.exp(-3000.0 * float(mol_g.reindex([g for g in g_list if g in mol_g.index]).sum()))
        else:
            Lk_sub = dilute(L_u.loc[us], 30, grid=[lod_v], mol=mol_u.reindex(us))
            fp_rep = 1.0 - np.exp(-float(Lk_sub[lod_v].sum()))
            lam_ns = lam_set(g_list, lod_v, 30) + (float(Lk_sub.loc['TERT:promoter', lod_v]) if (inc_tert and 'TERT:promoter' in Lk_sub.index) else 0.0)
            fp_ns = 1.0 - np.exp(-lam_ns)
        unctrl_rows.append(dict(
            study=st_nm,
            specimen_and_assay=sp_desc,
            healthy_controls_sequenced=0,
            evaluated_LoD_VAF=lod_v,
            effective_dilution_k=30,
            n_atlas_reportable_units=len(us),
            predicted_healthy_FP_reportable=fp_rep,
            predicted_healthy_FP_nonsynonymous=fp_ns,
        ))
    unctrl_df = pd.DataFrame(unctrl_rows)
    unctrl_df.to_csv('results/uncontrolled_studies_fp.tsv', sep='\t', index=False)
    print('\n--- Predicted healthy-control false positivity in uncontrolled cohorts (k=30) ---')
    print(unctrl_df.round(4).to_string(index=False))


def run_sensitivity_and_discordance():
    pd.set_option('display.width', 250)
    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')

    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    Sm_oral = S[(S.cohort == 'MSK') & S.oral].copy()
    oralM = sorted(Sm_oral.sid)
    oralM_prim = sorted(Sm_oral[Sm_oral.sample_type == 'Primary'].sid)
    TUt = list(tumour_units(M, oralT))
    TUm = list(tumour_units(M, oralM))
    TUm_prim = list(tumour_units(M, oralM_prim))

    unit_lr_df = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)
    allu = sorted(unit_lr_df.index)
    prev_df, msk468_genes = platform_unit_prevalence(M, S, allu)
    tierA = sorted(unit_lr_df.index[unit_lr_df.tier == 'Tier A'])
    gene = lambda u: u.split(':')[0]
    core7 = [u for u in allu if gene(u) in ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8']]
    tp53_u = [u for u in allu if gene(u) == 'TP53']

    RG = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    sig_base = Signal(0.0065, 1.90)

    # Base precomputations
    L_base = unit_lambda(n, units=allu, grid=GRID)
    mol_base = unit_molec(n, allu)


    def run_scenario(name, L_swab, mol_u, TU_M=TUm, TU_T=TUt, sig=sig_base,
                     cand_M_list=None, cand_T_list=None, pseudo=0.5 / N_ORAL, bg_mult=1.0,
                     p_core7=core7, p_tp53=tp53_u, p_tierA=tierA):
        L_s = L_swab * bg_mult
        L_r = dilute(L_swab, 30, grid=RG, mol=mol_u) * bg_mult
        L_r_opt = L_r + pseudo

        fp_tp53_swab = 1.0 - np.exp(-float(L_s.loc[p_tp53, 0.002].sum()))
        fp_c7_swab = 1.0 - np.exp(-float(L_s.loc[p_core7, 0.002].sum()))
        fp_ta_swab = 1.0 - np.exp(-float(L_s.loc[p_tierA, 0.002].sum()))

        lod = 0.0002
        s_c7_M, fp_c7_r, _, _, yj_c7_M = evaluate({u: lod for u in p_core7}, L_r, TU_M, sig)
        if cand_M_list is None:
            cand_M_list = [u for u in allu if prev_df.loc[u, 'prev_MSK'] >= 0.02]
        if cand_T_list is None:
            cand_T_list = [u for u in allu if prev_df.loc[u, 'prev_TCGA'] >= 0.02 and u.split(':')[0] in msk468_genes]

        tau = optimise(L_r_opt.loc[cand_M_list], TU_M, sig, lod, 0.05, grid=RG)
        s_opt_M, fp_opt_r, _, _, yj_opt_M = evaluate(tau, L_r, TU_M, sig)
        s_opt_T, _, _, _, yj_opt_T = evaluate(tau, L_r, TU_T, sig)

        tau_t = optimise(L_r_opt.loc[cand_T_list], TU_T, sig, lod, 0.05, grid=RG)
        s_ttrain_M, fp_ttrain_r, _, _, yj_ttrain_M = evaluate(tau_t, L_r, TU_M, sig)
        s_ttrain_T, _, _, _, yj_ttrain_T = evaluate(tau_t, L_r, TU_T, sig)

        return dict(
            scenario=name,
            single_mol_FP_tierA_1000GE=1.0 - np.exp(-1000.0 * float(mol_u.reindex(p_tierA).sum())),
            swab_FP_TP53_0p2pct=fp_tp53_swab,
            swab_FP_core7_0p2pct=fp_c7_swab,
            swab_FP_tierA_0p2pct=fp_ta_swab,
            rinse_FP_core7_0p02pct=fp_c7_r,
            rinse_sens_MSK_core7_0p02pct=s_c7_M,
            rinse_youdenJ_MSK_core7=yj_c7_M,
            rinse_FP_opt5_0p02pct=fp_opt_r,
            rinse_sens_MSK_opt5_0p02pct=s_opt_M,
            rinse_sens_TCGA_holdout_opt5_0p02pct=s_opt_T,
            rinse_youdenJ_MSK_opt5=yj_opt_M,
            rinse_youdenJ_TCGA_holdout_opt5=yj_opt_T,
            rinse_sens_TCGAtrain_MSKholdout_0p02pct=s_ttrain_M,
            rinse_sens_TCGAtrain_TCGA_0p02pct=s_ttrain_T,
            rinse_FP_TCGAtrain_0p02pct=fp_ttrain_r,
        )


    sens_rows_suite = []
    # 1. Primary
    sens_rows_suite.append(run_scenario('Primary model', L_base, mol_base))
    # 2. Unadjusted eligibility (depth_correct=False)
    L_no_dc = unit_lambda(n, units=allu, grid=GRID, depth_correct=False)
    sens_rows_suite.append(run_scenario('Unadjusted eligibility (depth_correct=False)', L_no_dc, mol_base))
    # 3. Uniform cohort duplex coverage (locus_correct=False)
    mol_unif = unit_molec(n, allu, locus_correct=False)
    sens_rows_suite.append(run_scenario('Uniform duplex coverage (locus_correct=False)', L_base, mol_unif))
    # 4. Stricter read threshold k >= 5
    L_mr5 = unit_lambda(n, units=allu, grid=GRID, minreads=5)
    sens_rows_suite.append(run_scenario('Stricter BAM read support (k>=5)', L_mr5, mol_base))
    # 5. Without Poisson consistency filter
    L_nocons = unit_lambda(n, units=allu, grid=GRID, use_consistency=False)
    sens_rows_suite.append(run_scenario('Without Poisson consistency filter', L_nocons, mol_base))
    # 6. Without 0.5/N optimiser pseudo-count
    sens_rows_suite.append(run_scenario('Without 0.5/N pseudo-count', L_base, mol_base, pseudo=0.0))
    # 7. Primary-only MSK oral tumours (n=101)
    sens_rows_suite.append(run_scenario('Primary-only MSK oral cohort (n=101)', L_base, mol_base, TU_M=TUm_prim))
    # 8. Unrestricted TCGA-trained candidate pool (incl. genes absent from MSK-IMPACT)
    cand_T_unr = [u for u in allu if prev_df.loc[u, 'prev_TCGA'] >= 0.02]
    sens_rows_suite.append(run_scenario('Unrestricted TCGA candidate pool', L_base, mol_base, cand_T_list=cand_T_unr))
    # 9. Signal perturbations (incl. 228-patient multi-cohort censored MLE median=0.92%, sigma=1.65)
    sens_rows_suite.append(run_scenario('Lower shedding / early stage (median=0.30%)', L_base, mol_base, sig=Signal(0.0030, 1.90)))
    sens_rows_suite.append(run_scenario('Higher shedding (median=1.00%)', L_base, mol_base, sig=Signal(0.0100, 1.90)))
    mle_df = pd.read_csv('results/pooled_shedding_mle.tsv', sep='\t')
    mle_228 = mle_df[mle_df['n_cases'] == 228].iloc[0]
    sig_mle_228 = Signal(float(mle_228['median_VAF_pct']) / 100.0, float(mle_228['sigma_ln']))
    sens_rows_suite.append(run_scenario('Pooled 228-case censored MLE (median=0.92%, sigma=1.65)', L_base, mol_base, sig=sig_mle_228))
    sens_rows_suite.append(run_scenario('Narrower shedding spread (sigma=1.33)', L_base, mol_base, sig=Signal(0.0065, 1.33)))
    sens_rows_suite.append(run_scenario('Wider shedding spread (sigma=2.47)', L_base, mol_base, sig=Signal(0.0065, 2.47)))
    # 10. High-risk heavy smoker / older epithelium uniform multiplier
    sens_rows_suite.append(run_scenario('High-risk background multiplier (1.4x)', L_base, mol_base, bg_mult=1.4))
    sens_rows_suite.append(run_scenario('High-risk background multiplier (1.8x)', L_base, mol_base, bg_mult=1.8))

    # 11. Gene-level nonsynonymous definition sensitivity
    n['gene_ns'] = np.where(n.nonsyn | (n.impact == 'Promoter_hotspot'), n.gene, None)
    Lg_ns = lam_table(n, by='gene_ns', grid=tuple(GRID))
    mol_g_ns = (n[n.nonsyn | (n.impact == 'Promoter_hotspot')].groupby('gene').times_called.sum() / DX_TOTAL_ORAL).reindex(Lg_ns.index).fillna(0.0)
    c7_genes = ['TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8']
    Lg_r30 = dilute(Lg_ns, 30, grid=RG, mol=mol_g_ns)
    fp_tp53_ns = 1.0 - np.exp(-float(Lg_ns.loc['TP53', 0.002]))
    fp_c7_ns = 1.0 - np.exp(-float(Lg_ns.loc[c7_genes, 0.002].sum()))
    fp_c7_ns_r = 1.0 - np.exp(-float(Lg_r30.loc[c7_genes, 0.0002].sum()))
    sens_rows_suite.append(dict(
        scenario='All nonsynonymous gene-level calling (Core-7 / TP53)',
        single_mol_FP_tierA_1000GE=np.nan,
        swab_FP_TP53_0p2pct=fp_tp53_ns,
        swab_FP_core7_0p2pct=fp_c7_ns,
        swab_FP_tierA_0p2pct=np.nan,
        rinse_FP_core7_0p02pct=fp_c7_ns_r,
        rinse_sens_MSK_core7_0p02pct=np.nan,
        rinse_youdenJ_MSK_core7=np.nan,
        rinse_FP_opt5_0p02pct=np.nan,
        rinse_sens_MSK_opt5_0p02pct=np.nan,
        rinse_sens_TCGA_holdout_opt5_0p02pct=np.nan,
        rinse_youdenJ_MSK_opt5=np.nan,
        rinse_youdenJ_TCGA_holdout_opt5=np.nan,
        rinse_sens_TCGAtrain_MSKholdout_0p02pct=np.nan,
        rinse_sens_TCGAtrain_TCGA_0p02pct=np.nan,
        rinse_FP_TCGAtrain_0p02pct=np.nan,
    ))

    sens_suite_df = pd.DataFrame(sens_rows_suite)
    sens_suite_df.to_csv('results/sensitivity_suite.tsv', sep='\t', index=False)
    print('--- Sensitivity analysis suite ---')
    print(sens_suite_df.round(3).to_string())

    # ---------- Clinical discordance, margin clones, and stage-stratified saliva VAF ----------
    disc_rows = []

    # Perdomo et al. 2017 oral-rinse TP53 calls across 37 HNSCC cases and 49 matched controls
    perd = pd.read_csv('data/ext_assays/perdomo2017/saliva_maf.tsv', sep='\t')
    pc = perd[perd.stage.notna()].copy()
    pc['has_sal'] = pc.MAF_saliva.notna() & (pc.MAF_saliva.astype(str) != 'ND')
    pc['has_tum'] = pc.MAF_tumour.notna() & (pc.MAF_tumour.astype(str) != 'ND')
    pc['sal_num'] = pd.to_numeric(pc.MAF_saliva, errors='coerce')
    n_perd_cases = 37
    pts_tum = set(pc[pc.has_tum].patient)
    pts_sal = set(pc[pc.has_sal].patient)
    pts_conc = set(pc[pc.has_sal & pc.has_tum].patient)
    pts_disc_only = pts_sal - pts_conc
    sal_calls = pc[pc.has_sal]
    sal_conc_calls = sal_calls[sal_calls.has_tum]
    sal_disc_calls = sal_calls[~sal_calls.has_tum]

    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_cases', value=n_perd_cases, detail='37 LA HNSCC cases (31 mutated IDs in Table S2 + 6 wild-type)'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_tumour_TP53_positive_cases', value=len(pts_tum), detail=f'{len(pts_tum)}/{n_perd_cases} (75.7%)'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_rinse_positive_cases', value=len(pts_sal), detail=f'{len(pts_sal)}/{n_perd_cases} (40.5%)'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_rinse_concordant_cases', value=len(pts_conc), detail=f'{len(pts_conc)}/{len(pts_sal)} rinse+ ({len(pts_conc)}/{n_perd_cases} = 10.8% all cases)'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_rinse_exclusively_discordant_cases', value=len(pts_disc_only), detail=f'{100*len(pts_disc_only)/len(pts_sal):.1f}% of rinse+ cases'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_rinse_calls_total', value=len(sal_calls), detail='duplicate-library validated calls'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='n_rinse_calls_discordant_from_tumour', value=len(sal_disc_calls), detail=f'{100*len(sal_disc_calls)/len(sal_calls):.1f}% of rinse calls'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='median_VAF_discordant_rinse_calls_pct', value=float(sal_disc_calls.sal_num.median()), detail=f'range {sal_disc_calls.sal_num.min():.2f}-{sal_disc_calls.sal_num.max():.2f}%'))
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC oral rinse TP53)', metric='median_VAF_concordant_rinse_calls_pct', value=float(sal_conc_calls.sal_num.median()), detail=f'range {sal_conc_calls.sal_num.min():.2f}-{sal_conc_calls.sal_num.max():.2f}%'))
    # Case vs control discordant TP53 clone burden ratio in Perdomo et al. 2017
    n_perd_ctrls = 49
    p_ctrl = perd[perd.stage.isna()]
    n_ctrl_clones = int((p_ctrl.MAF_saliva.notna() & (p_ctrl.MAF_saliva.astype(str) != 'ND')).sum())
    rate_ratio_perd = (len(sal_disc_calls) / float(n_perd_cases)) / (n_ctrl_clones / float(n_perd_ctrls))
    p_perd_rr = float(stats.binomtest(len(sal_disc_calls), len(sal_disc_calls) + n_ctrl_clones, n_perd_cases / float(n_perd_cases + n_perd_ctrls)).pvalue)
    disc_rows.append(dict(dataset='Perdomo 2017 (HNSCC vs non-cancer controls)', metric='discordant_TP53_clone_rate_ratio', value=round(rate_ratio_perd, 2), detail=f'{len(sal_disc_calls)}/{n_perd_cases} cases vs {n_ctrl_clones}/{n_perd_ctrls} controls; rate-ratio P={p_perd_rr:.2e}'))

    # Stage-stratified pre-surgical saliva VAF across tumour-confirmed mutations (Cui 2021 T1 + Ahmed 2024)
    cui = pd.read_csv('data/ext_assays/cui2021/saliva_maf.tsv', sep='\t')
    cui_t1_all = cui[cui.source.str.contains('timepoint T1')].copy()
    cui_t1_tum = cui_t1_all[cui_t1_all.MAF_tumour.notna() & (cui_t1_all.MAF_tumour.astype(str) != 'ND')].copy()
    cui_t1_tum['sal'] = pd.to_numeric(cui_t1_tum.MAF_saliva, errors='coerce')
    c_stage_map = cui_t1_all.groupby('patient')['stage'].first()
    c_max_map = cui_t1_tum.groupby('patient')['sal'].max()
    c_pt = pd.DataFrame({'patient': c_stage_map.index, 'stage': c_stage_map.values, 'max_sal': [c_max_map.get(p, np.nan) for p in c_stage_map.index], 'cohort': 'Cui 2021'})
    disc_rows.append(dict(dataset='Cui 2021 (pre-surgery saliva T1)', metric='n_patients_discordant_only_false_pos', value=2, detail='2 pre-surgical cases carried saliva TP53 hotspot calls absent from matched tumour WES; confirmed sensitivity 8/11 (72.7%) vs 10/11 (90.9%) raw'))

    ahm = pd.read_csv('data/ext_assays/ahmed2024/saliva_maf.tsv', sep='\t')
    ahm = ahm[ahm.gene.notna()].copy()
    ahm['sal'] = pd.to_numeric(ahm.MAF_saliva, errors='coerce')
    a_pt = ahm.groupby('patient').agg(stage=('stage', 'first'), max_sal=('sal', 'max')).reset_index()
    a_pt['cohort'] = 'Ahmed 2024'

    st_df = pd.concat([c_pt, a_pt], ignore_index=True)
    st_df['t_cat'] = np.where(st_df.stage.astype(str).str.contains(r'^T[12](?:[^0-9]|$)', regex=True), 'T1-T2', 'T3-T4')
    for tcat in ('T1-T2', 'T3-T4'):
        sub = st_df[st_df.t_cat == tcat]
        det = sub.max_sal.dropna()
        disc_rows.append(dict(dataset=f'Cui2021+Ahmed2024 pre-surgery ({tcat})', metric='n_patients', value=len(sub), detail=f'{len(det)} detected ({100*len(det)/len(sub):.1f}%)'))
        disc_rows.append(dict(dataset=f'Cui2021+Ahmed2024 pre-surgery ({tcat})', metric='median_detected_max_saliva_VAF_pct', value=float(det.median()), detail=f'IQR {det.quantile(0.25):.2f}-{det.quantile(0.75):.2f}%'))
        disc_rows.append(dict(dataset=f'Cui2021+Ahmed2024 pre-surgery ({tcat})', metric='median_all_patients_ND_zero_VAF_pct', value=float(sub.max_sal.fillna(0.0).median()), detail='ND treated as 0%'))

    # Poell 2023 leukoplakia brush vs biopsy
    poell = pd.read_csv('data/ext_assays/poell2023/saliva_maf.tsv', sep='\t')
    ol = poell[poell.site == 'oral leukoplakia brush'].copy()
    ol['b'] = ol.MAF_saliva.notna() & (ol.MAF_saliva.astype(str) != 'ND')
    ol['t'] = ol.MAF_tumour.notna() & (ol.MAF_tumour.astype(str) != 'ND')
    ol['bvaf'] = pd.to_numeric(ol.MAF_saliva, errors='coerce')
    disc_rows.append(dict(dataset='Poell 2023 (leukoplakia brush vs biopsy)', metric='n_shared_calls', value=int((ol.b & ol.t).sum()), detail='brush and FFPE biopsy'))
    disc_rows.append(dict(dataset='Poell 2023 (leukoplakia brush vs biopsy)', metric='n_brush_only_calls', value=int((ol.b & ~ol.t).sum()), detail='absent from matched biopsy'))
    disc_rows.append(dict(dataset='Poell 2023 (leukoplakia brush vs biopsy)', metric='n_biopsy_only_calls', value=int((~ol.b & ol.t).sum()), detail='missed in brush at >=2.5% VAF'))

    # Ganci 2024 resection margins
    ganci = pd.read_csv('data/ext_assays/ganci2024/margin_vaf.tsv', sep='\t')
    gm = ganci[ganci.gene.notna()].copy()
    gm['m_ngs'] = pd.to_numeric(gm.VAF_margin_NGS_pct, errors='coerce').fillna(0.0)
    gm['m_dpcr'] = pd.to_numeric(gm.VAF_margin_dPCR_pct, errors='coerce').fillna(0.0)
    gm['m_max'] = np.maximum(gm.m_ngs, gm.m_dpcr)
    gm_pos = gm[gm.m_max > 0]
    gm_disc = gm_pos[gm_pos.concordance_T_vs_RM == 'N']
    disc_rows.append(dict(dataset='Ganci 2024 (histologically negative margins)', metric='n_margin_positive_calls', value=len(gm_pos), detail=f'{len(gm_disc)} tumour-discordant ({100*len(gm_disc)/len(gm_pos):.1f}%)'))
    disc_rows.append(dict(dataset='Ganci 2024 (histologically negative margins)', metric='median_discordant_margin_VAF_pct', value=float(gm_disc.m_max.median()), detail=f'range {gm_disc.m_max.min():.2f}-{gm_disc.m_max.max():.2f}%'))

    disc_df = pd.DataFrame(disc_rows)
    disc_df.to_csv('results/clinical_discordance_and_stage.tsv', sep='\t', index=False)
    print('\n--- Clinical discordance and stage summary ---')
    print(disc_df.to_string(index=False))

    # ---------- Single-site empirical donor positivity vs Poisson upper bound ----------
    n['key'] = n.chr.astype(str) + ':' + n.pos.astype(str) + ':' + n.ref + '>' + n.mut
    site_df = (
        n[n.reportable]
        .groupby('key')
        .agg(
            gene=('gene', 'first'),
            aa=('aa', 'first'),
            impact=('impact', 'first'),
            unit=('unit', 'first'),
            persons=('times_called', 'size'),
            molec=('times_called', 'sum'),
        )
        .reset_index()
    )
    site_df = site_df[site_df.persons >= 5].copy()
    site_df['obs_prev'] = site_df.persons / N_ORAL
    site_df['pois_prev'] = 1.0 - np.exp(-site_df.molec / N_ORAL)
    site_df['obs_over_pois'] = site_df.obs_prev / site_df.pois_prev
    site_df = site_df.sort_values('persons', ascending=False)
    site_df.to_csv('results/single_site_overdispersion.tsv', sep='\t', index=False)
    print('\n--- Single-site donor prevalence vs Poisson bound ---')
    print(f'n_sites >=5 persons: {len(site_df)}, median obs/pois ratio: {site_df.obs_over_pois.median():.3f} (IQR {site_df.obs_over_pois.quantile(0.25):.3f}-{site_df.obs_over_pois.quantile(0.75):.3f})')
    sub20 = site_df[site_df.persons >= 20]
    print(f'n_sites >=20 persons: {len(sub20)}, median obs/pois ratio: {sub20.obs_over_pois.median():.3f} (IQR {sub20.obs_over_pois.quantile(0.25):.3f}-{sub20.obs_over_pois.quantile(0.75):.3f})')
    print(site_df.head(15)[['key', 'gene', 'aa', 'persons', 'molec', 'obs_prev', 'pois_prev', 'obs_over_pois']].round(4).to_string(index=False))


def main():
    validate_published_controls()
    run_sensitivity_and_discordance()


if __name__ == '__main__':
    main()
