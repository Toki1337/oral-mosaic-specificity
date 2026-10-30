# Whole-mouth oral-rinse dilution frontier, threshold optimisation, MILP check, and single-locus MRD coincidence
import sys
sys.path.insert(0, 'scripts/lib')
import numpy as np
import pandas as pd
import json
from scipy import optimize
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


def optimise_rinse_thresholds():
    pd.set_option('display.width', 250)
    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    TUt = list(tumour_units(M, oralT))
    TUm = list(tumour_units(M, oralM))
    L1 = unit_lambda(n, grid=GRID)
    allu = sorted(set(u for us in TUt + TUm for u in us) | set(L1.index))
    L1 = L1.reindex(allu).fillna(0.0)
    mol = unit_molec(n, allu)
    prev_df, msk468_genes = platform_unit_prevalence(M, S, allu)

    with open('results/panels.json') as fh:
        P = json.load(fh)

    RG = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]  # LoD grid in oral rinse VAF


    def rinse_L(k):
        Lk = dilute(L1, k, grid=RG, mol=mol)
        return Lk + 0.5 / N_ORAL  # +0.5 pseudo-clone smoothing for optimisation


    sig = Signal(0.0065, 1.90)  # Wang 2015 STM: saliva mutant fraction in oral cavity cancer, median 0.65% (IQR 0.17-2.2%)
    print('signal quantiles (5,25,50,75,95%):', [round(float(np.exp(sig.mu + sig.s * z)) * 100, 3) for z in (-1.645, -0.674, 0, 0.674, 1.645)])

    rows = []
    taus = {}
    cand_M = [u for u in allu if prev_df.loc[u, 'prev_MSK'] >= 0.02]
    # Restrict TCGA training candidates to genes covered by MSK-IMPACT468 so cross-cohort holdout on MSK measures assayed markers
    cand_T = [u for u in allu if prev_df.loc[u, 'prev_TCGA'] >= 0.02 and u.split(':')[0] in msk468_genes]

    for k in (10, 30, 50):
        Lk = rinse_L(k)
        Lk_raw = Lk - 0.5 / N_ORAL
        for lod in RG:
            for nm, us in P.items():
                tau = {u: lod for u in us}
                for coh, TU in (('MSK', TUm), ('TCGA', TUt)):
                    s, fp, _, pos_c, yj = evaluate(tau, Lk_raw, TU, sig)
                    rows.append(dict(k=k, LoD=lod, panel=nm, cohort=coh, sens=s, FP=fp, pos_cancer=pos_c, youden_J=yj))
            for fpmax in (0.01, 0.05):
                tau = optimise(Lk.loc[cand_M], TUm, sig, lod, fpmax, grid=RG)
                taus[f'{k}|{lod}|{fpmax}'] = tau
                for coh, TU in (('MSK', TUm), ('TCGA', TUt)):
                    s, fp, _, pos_c, yj = evaluate(tau, Lk_raw, TU, sig)
                    rows.append(dict(k=k, LoD=lod, panel=f'Optimised (FP<={fpmax:g}; trained MSK)', cohort=coh, sens=s, FP=fp, pos_cancer=pos_c, youden_J=yj))
                tau_t = optimise(Lk.loc[cand_T], TUt, sig, lod, fpmax, grid=RG)
                taus[f'T{k}|{lod}|{fpmax}'] = tau_t
                for coh, TU in (('MSK', TUm), ('TCGA', TUt)):
                    s, fp, _, pos_c, yj = evaluate(tau_t, Lk_raw, TU, sig)
                    rows.append(dict(k=k, LoD=lod, panel=f'Optimised (FP<={fpmax:g}; trained TCGA)', cohort=coh, sens=s, FP=fp, pos_cancer=pos_c, youden_J=yj))

    R = pd.DataFrame(rows)
    R.to_csv('results/rinse_frontier.tsv', sep='\t', index=False)
    with open('results/rinse_gates.json', 'w') as fh:
        json.dump(taus, fh, indent=2)

    for k in (30,):
        for coh in ('MSK', 'TCGA'):
            x = R[(R.k == k) & (R.cohort == coh)].assign(v=lambda d: [f'{a:.2f}/{b:.3f}' for a, b in zip(d.sens, d.FP)]).pivot(index='panel', columns='LoD', values='v')
            print(f'--- k={k} cohort={coh}: tumour sensitivity and FP across rinse LoD ---')
            print(x.to_string())
    print({k: v for k, v in taus.items() if k in ('30|0.0002|0.05', '30|0.0005|0.01')})


    # Mixed-integer linear programming (MILP) optimality check for discrete threshold allocation
    def solve_exact_milp(L_opt_sub, TU_train, sig_obj, lod_floor, fp_budget, grid):
        gates = [g for g in grid if g >= lod_floor]
        U_cand = list(L_opt_sub.index)
        nU, nG, nP = len(U_cand), len(gates), len(TU_train)
        S_vals = [sig_obj.S(g) for g in gates]
        w_g = [S_vals[g] - (S_vals[g + 1] if g + 1 < nG else 0.0) for g in range(nG)]
        lam_budget = -np.log(1.0 - fp_budget)
        n_vars = nU * nG + nP * nG
        c = np.zeros(n_vars)
        for p_i in range(nP):
            for g_i in range(nG):
                c[nU * nG + p_i * nG + g_i] = -w_g[g_i] / nP
        integrality = np.zeros(n_vars)
        integrality[: nU * nG] = 1
        A_rows, b_ub = [], []
        for u_i in range(nU):
            r = np.zeros(n_vars)
            r[u_i * nG : (u_i + 1) * nG] = 1.0
            A_rows.append(r)
            b_ub.append(1.0)
        r_b = np.zeros(n_vars)
        for u_i, u in enumerate(U_cand):
            for g_i, g_val in enumerate(gates):
                r_b[u_i * nG + g_i] = float(L_opt_sub.loc[u, g_val])
        A_rows.append(r_b)
        b_ub.append(lam_budget)
        u_map = {u: i for i, u in enumerate(U_cand)}
        for p_i, us in enumerate(TU_train):
            p_u_idx = [u_map[u] for u in us if u in u_map]
            for g_i in range(nG):
                r = np.zeros(n_vars)
                r[nU * nG + p_i * nG + g_i] = 1.0
                for u_i in p_u_idx:
                    for h_i in range(g_i + 1):
                        r[u_i * nG + h_i] = -1.0
                A_rows.append(r)
                b_ub.append(0.0)
        res = optimize.milp(
            c=c,
            integrality=integrality,
            bounds=optimize.Bounds(np.zeros(n_vars), np.ones(n_vars)),
            constraints=optimize.LinearConstraint(np.array(A_rows), -np.inf, np.array(b_ub)),
        )
        x_sol = res.x[: nU * nG].reshape(nU, nG)
        tau_sol = {}
        for u_i, u in enumerate(U_cand):
            sel = np.where(x_sol[u_i] > 0.5)[0]
            if len(sel) == 1:
                tau_sol[u] = gates[sel[0]]
        return tau_sol


    Lk30 = rinse_L(30)
    Lk30_raw = Lk30 - 0.5 / N_ORAL
    milp_rows = []
    for train_lbl, cand_u, TU_tr in [('Trained MSK', cand_M, TUm), ('Trained TCGA (IMPACT468)', cand_T, TUt)]:
        for fp_b in (0.01, 0.05):
            tau_g = optimise(Lk30.loc[cand_u], TU_tr, sig, 0.0002, fp_b, grid=RG)
            tau_m = solve_exact_milp(Lk30.loc[cand_u], TU_tr, sig, 0.0002, fp_b, grid=RG)
            sg_M, fpg, _, _, jg_M = evaluate(tau_g, Lk30_raw, TUm, sig)
            sg_T, _, _, _, jg_T = evaluate(tau_g, Lk30_raw, TUt, sig)
            sm_M, fpm, _, _, jm_M = evaluate(tau_m, Lk30_raw, TUm, sig)
            sm_T, _, _, _, jm_T = evaluate(tau_m, Lk30_raw, TUt, sig)
            tr_gap = (sm_M - sg_M) if 'MSK' in train_lbl else (sm_T - sg_T)
            milp_rows.append(dict(
                training_cohort=train_lbl,
                FP_budget=fp_b,
                greedy_FP=fpg,
                greedy_sens_MSK=sg_M,
                greedy_sens_TCGA=sg_T,
                exact_MILP_FP=fpm,
                exact_MILP_sens_MSK=sm_M,
                exact_MILP_sens_TCGA=sm_T,
                training_optimality_gap=max(0.0, tr_gap),
                identical_thresholds=(tau_g == tau_m),
            ))
    milp_df = pd.DataFrame(milp_rows)
    milp_df.to_csv('results/rinse_milp_check.tsv', sep='\t', index=False)
    print('\n--- MILP threshold verification (k=30, LoD=0.02%) ---')
    print(milp_df.round(5).to_string(index=False))


def compute_single_locus_mrd_risk():
    pd.set_option('display.width', 250)
    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    oral = set(S[S.oral & S.cohort.isin(['TCGA', 'MSK'])].sid)

    dx_map = gene_or_prom_dx(n)
    n['key'] = n.chr.astype(str) + ':' + n.pos.astype(str) + ':' + n.ref + '>' + n.mut
    site = n.groupby('key').agg(persons=('times_called', 'size'), molec=('times_called', 'sum'))

    ACGT = {'A', 'C', 'G', 'T'}
    Mo = M[M.sid.isin(oral) & M.nonsyn & M.ref.isin(ACGT) & M.alt.isin(ACGT)].copy()
    Mo['key'] = Mo.chr.astype(str) + ':' + Mo.pos.astype(str) + ':' + Mo.ref + '>' + Mo.alt
    Mo['loc_key'] = np.where(Mo.impact == 'Promoter_hotspot', 'TERT:promoter', Mo.gene.astype(str))
    Mo['dx_eff'] = Mo['loc_key'].map(dx_map).fillna(DX_TOTAL_ORAL)
    Mo = Mo.join(site, on='key')
    Mo[['persons', 'molec']] = Mo[['persons', 'molec']].fillna(0).astype(int)
    Mo['mu_per_GE'] = Mo['molec'] / Mo['dx_eff']
    for D in (1000, 3000, 10000):
        Mo[f'Pcoinc_{D}GE'] = 1.0 - np.exp(-D * Mo.mu_per_GE)
    Mo['pct_healthy_with_clone_at_locus_depth'] = 100.0 * Mo.persons / N_ORAL
    Mo['pct_healthy_at_mean_665GE'] = 100.0 * (1.0 - np.exp(-Mo.mu_per_GE * (DX_TOTAL_ORAL / N_ORAL)))

    out = []
    for g in ['TP53', 'TERT', 'PIK3CA', 'HRAS', 'CDKN2A', 'NOTCH1', 'FAT1', 'CASP8', 'ALL panel genes']:
        d = Mo if g.startswith('ALL') else Mo[Mo.gene == g]
        out.append(dict(
            gene=g,
            n_tumour_SNVs=len(d),
            frac_seen_in_normal=float((d.persons > 0).mean()),
            median_pct_healthy=float(d.pct_healthy_with_clone_at_locus_depth.median()),
            frac_Pcoinc_gt5pct_at_3000GE=float((d.Pcoinc_3000GE > 0.05).mean()),
            frac_Pcoinc_gt20pct_at_3000GE=float((d.Pcoinc_3000GE > 0.20).mean()),
            frac_Pcoinc_gt5pct_at_10000GE=float((d.Pcoinc_10000GE > 0.05).mean()),
            mean_Pcoinc_3000GE=float(d.Pcoinc_3000GE.mean()),
        ))
    O = pd.DataFrame(out)
    O.to_csv('results/mrd_gene_coincidence.tsv', sep='\t', index=False)
    print(O.round(3).to_string())

    # Aggregate tumour and normal calls by nucleotide substitution (chr:pos:ref>alt)
    def fmt_label(row):
        aa = row['aa']
        if pd.notna(aa) and str(aa) not in ('', 'None', 'nan'):
            return f"{row['gene']}:{aa}"
        return f"{row['gene']}:splice_{row['chr']}:{int(row['pos'])}{row['ref']}>{row['alt']}"

    Mo['site_label'] = [fmt_label(r) for _, r in Mo.iterrows()]
    T = (
        Mo.groupby('key')
        .agg(
            site=('site_label', 'first'),
            gene=('gene', 'first'),
            impact=('impact', 'first'),
            n_oral_tumours=('sid', 'nunique'),
            healthy_persons_with_clone=('persons', 'first'),
            mutant_molecules=('molec', 'first'),
            dx_eff=('dx_eff', 'first'),
            P_coincidence_1000GE=('Pcoinc_1000GE', 'first'),
            P_coincidence_3000GE=('Pcoinc_3000GE', 'first'),
            P_coincidence_10000GE=('Pcoinc_10000GE', 'first'),
        )
        .sort_values(['n_oral_tumours', 'P_coincidence_3000GE'], ascending=[False, False])
    )
    T['variant_key'] = T.index
    T = T.set_index('site')
    T.to_csv('results/mrd_site_coincidence.tsv', sep='\t')
    print(T.head(20).round(3).to_string())
    print('Share of TP53-mutant patients with >5% coincidence under TP53-only tracking:', round(float((Mo[Mo.gene == 'TP53'].groupby('sid').Pcoinc_3000GE.min() > 0.05).mean()), 3))


def main():
    optimise_rinse_thresholds()
    compute_single_locus_mrd_risk()


if __name__ == '__main__':
    main()
