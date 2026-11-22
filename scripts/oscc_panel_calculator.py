#!/usr/bin/env python3
"""Standalone command-line oral panel specificity, VAF threshold allocator,
single-sample continuous Bayesian LLR (T_LLR) scorer, and >=2-of-L MRD calculator."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'scripts/lib'))

import numpy as np
import pandas as pd
from scipy import stats
from core import GRID, N_ORAL, Signal, dilute, evaluate, optimise
from llr import (
    VARIANT_CLASS_ALIASES,
    build_llr_vaf_grid,
    parse_cli_motif_group,
    simulate_null_llr,
)

MOTIF_COLUMNS = [
    ('APOBEC', 'APOBEC (TCW>T/G)'),
    ('CpG', 'Aging CpG>TpG (NCG>T)'),
    ('CtoA', 'C>A transversion'),
    ('Other', 'Other SNV'),
    ('Indel', 'Indel_or_MNV'),
]


def _parse_case_sets(col_series, n_cases):
    cases = [set() for _ in range(n_cases)]
    for unit_name, raw_val in col_series.items():
        if pd.isna(raw_val) or not str(raw_val).strip():
            continue
        for tok in str(raw_val).split(';'):
            if tok.strip():
                cases[int(tok)].add(unit_name)
    return cases


def load_reference_rates():
    ref_path = ROOT / 'scripts' / 'reference_unit_rates.tsv'
    ref_df = pd.read_csv(ref_path, sep='\t', index_col='unit')
    allu = sorted(ref_df.index)
    ref_df = ref_df.loc[allu]
    L_base = pd.DataFrame(
        {g: ref_df[f'lam_{g:g}'].astype(float) for g in GRID},
        index=allu,
    )
    mol_base = ref_df['mol_per_ge'].astype(float)
    TUm = _parse_case_sets(ref_df['msk_case_idx'], int(ref_df['n_msk_total'].iloc[0]))
    TUt = _parse_case_sets(ref_df['tcga_case_idx'], int(ref_df['n_tcga_total'].iloc[0]))
    return ref_df, allu, L_base, mol_base, TUm, TUt


def main():
    parser = argparse.ArgumentParser(description='OSCC Epithelial Background Specificity & Bayesian LLR Calculator')
    parser.add_argument(
        '--genes',
        type=str,
        default='ALL',
        help='Gene panel scope: ALL (274 panel genes, default), TIER_A, CORE_7, or comma-separated HUGO symbols',
    )
    parser.add_argument(
        '--specimen',
        choices=['swab', 'rinse'],
        default='rinse',
        help='Specimen type: focal swab/brush (k=1) or whole-mouth rinse (default: rinse)',
    )
    parser.add_argument('--k', type=int, default=30, help='Whole-mouth effective dilution factor k for rinse (default: 30)')
    parser.add_argument('--lod', type=float, default=0.0002, help='Analytical VAF limit of detection as fraction (default: 0.0002)')
    parser.add_argument('--fp-budget', type=float, default=0.05, help='Maximum healthy false-positive budget (default: 0.05)')
    parser.add_argument('--exposure-mult', type=float, default=1.0, help='Epithelial background multiplier (default: 1.0)')
    parser.add_argument('--wbc-frac', type=float, default=0.50, help='Salivary leukocyte DNA fraction (default: 0.50)')
    parser.add_argument('--mrd-ge', type=int, default=3000, help='Input haploid genome equivalents for MRD design (default: 3000)')
    parser.add_argument('--mrd-loci', type=int, default=8, help='Tracked private coding SNVs L for >=2-of-L MRD design (default: 8)')
    parser.add_argument('--mrd-ctdna-vaf', type=float, default=0.0002, help='Target ctDNA VAF fraction for MRD sensitivity (default: 0.0002)')
    parser.add_argument(
        '--score-variants',
        type=str,
        default=None,
        help='Optional comma-separated sample variants GENE:CLASS:VAF[:TRI] (or NONE) for single-sample Bayesian LLR scoring',
    )
    parser.add_argument(
        '--scoring-prior',
        choices=['atlas_combined', 'locked_msk'],
        default='atlas_combined',
        help='Unit prevalence prior for --score-variants: atlas_combined (default) or locked_msk',
    )
    parser.add_argument(
        '--cna-status',
        choices=['not_assayed', 'negative', 'positive'],
        default='not_assayed',
        help='Paired lcWGS somatic CNA assay status: not_assayed (default), negative, or positive',
    )
    args = parser.parse_args()

    ref_df, allu, L_base, mol_base, TUm, TUt = load_reference_rates()
    all_panel_genes = sorted({u.split(':')[0] for u in allu})
    genes_arg = args.genes.strip()
    if genes_arg.upper() == 'ALL':
        genes_mode = 'ALL'
        genes_req = all_panel_genes
        panel_units = list(allu)
    elif genes_arg.upper() == 'TIER_A':
        genes_mode = 'TIER_A'
        panel_units = [u for u in allu if ref_df.loc[u, 'tier'] == 'Tier A']
        genes_req = sorted({u.split(':')[0] for u in panel_units})
    elif genes_arg.upper() == 'CORE_7':
        genes_mode = 'CORE_7'
        panel_units = [u for u in allu if int(ref_df.loc[u, 'in_core7']) == 1]
        genes_req = sorted({u.split(':')[0] for u in panel_units})
    else:
        genes_mode = 'CUSTOM'
        genes_req = [g.strip() for g in genes_arg.split(',') if g.strip()]
        panel_units = [u for u in allu if u.split(':')[0] in set(genes_req)]
    if not panel_units:
        raise SystemExit(f'No reportable marker units matched --genes: {args.genes}')
    panel_unit_set = set(panel_units)
    genes_req_set = set(genes_req)

    k_eff = 1 if args.specimen == 'swab' else args.k
    base_grid = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05] if args.specimen == 'swab' else [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    eval_grid = sorted(set([args.lod, *base_grid]))
    L_spec = dilute(L_base, k_eff, grid=eval_grid, mol=mol_base) * args.exposure_mult
    if k_eff == 1:
        for t_col in L_base.columns:
            if t_col in L_spec.columns:
                L_spec[t_col] = L_base[t_col] * args.exposure_mult
        L_spec = pd.DataFrame(
            np.maximum.accumulate(L_spec.to_numpy()[:, ::-1], axis=1)[:, ::-1],
            index=L_spec.index,
            columns=L_spec.columns,
        )

    lam_naive = float(L_spec.loc[panel_units, args.lod].sum())
    fp_pois = 1.0 - np.exp(-lam_naive)
    r_hi = float(ref_df['nb_r_hi'].iloc[0])
    r_lo = float(ref_df['nb_r_lo'].iloc[0])
    fp_nb_hi = 1.0 - (1.0 + lam_naive / r_hi) ** (-r_hi)
    fp_nb_lo = 1.0 - (1.0 + lam_naive / r_lo) ** (-r_lo)
    mol_1k = 1000.0 * float(mol_base.reindex(panel_units).sum()) * args.exposure_mult

    if args.specimen == 'swab':
        # Focal mucosal brush shedding anchored to Poell et al. 2023 lesion brushes (median VAF 11.6%, 5th pct at 2.5% calling cutoff)
        med_shed = 0.1160
        sig_shed = float(np.log(0.1160 / 0.025) / stats.norm.ppf(0.95))
    else:
        med_shed = 0.0065 * (30.0 / float(k_eff))
        sig_shed = 1.90
    sig = Signal(med_shed, sig_shed)

    s_naive_M, _, _, raw_M, yj_naive_M = evaluate({u: args.lod for u in panel_units}, L_spec, TUm, sig)
    opt_cands = [u for u in panel_units if float(ref_df.loc[u, 'prev_MSK'] if pd.notna(ref_df.loc[u, 'prev_MSK']) else 0.0) >= 0.02]
    if not opt_cands:
        opt_cands = list(panel_units)
    tau_opt = optimise((L_spec + 0.5 / N_ORAL).loc[opt_cands], TUm, sig, args.lod, args.fp_budget, grid=eval_grid)
    s_opt_M, fp_opt, _, _, yj_opt_M = evaluate(tau_opt, L_spec, TUm, sig)
    s_opt_T, _, _, _, yj_opt_T = evaluate(tau_opt, L_spec, TUt, sig)

    L_mrd = max(2, int(args.mrd_loci))
    mu_neut = float(ref_df['mu_neutral_site'].iloc[0]) * args.exposure_mult
    p_bg_loc = 1.0 - np.exp(-args.mrd_ge * mu_neut)
    fp_2ofL = max(0.0, 1.0 - ((1.0 - p_bg_loc) ** L_mrd) - L_mrd * p_bg_loc * ((1.0 - p_bg_loc) ** (L_mrd - 1)))
    p_det_loc = 1.0 - np.exp(-args.mrd_ge * args.mrd_ctdna_vaf)
    sens_2ofL = max(0.0, 1.0 - ((1.0 - p_det_loc) ** L_mrd) - L_mrd * p_det_loc * ((1.0 - p_det_loc) ** (L_mrd - 1)))

    snv_rows = []
    seen_snvs = set()
    for u in allu:
        if u.split(':')[0] not in genes_req_set:
            continue
        snv_lbl = str(ref_df.loc[u, 'top_oscc_snv'] or '')
        snv_mu = float(ref_df.loc[u, 'top_snv_mol_per_ge'])
        if snv_lbl and snv_lbl != 'nan' and snv_lbl not in seen_snvs and snv_mu > 0:
            seen_snvs.add(snv_lbl)
            p_c = 1.0 - np.exp(-args.mrd_ge * args.exposure_mult * snv_mu)
            snv_rows.append((p_c, snv_lbl))
    snv_rows.sort(reverse=True)

    w_wbc = float(np.clip(args.wbc_frac, 0.0, 1.0))
    blood_rep_1k = float(ref_df.loc[panel_units, 'blood_rep_per_1000ge'].sum())
    dual_1mol_1kge_fp = 1.0 - np.exp(-((1.0 - w_wbc) * mol_1k + w_wbc * blood_rep_1k))

    summary = {
        'genes_requested': 'ALL (274 panel genes)' if genes_mode == 'ALL' else genes_req,
        'matched_reportable_units': len(panel_units),
        'specimen': args.specimen,
        'dilution_k': k_eff,
        'analytical_LoD_pct': round(100.0 * args.lod, 4),
        'exposure_multiplier': args.exposure_mult,
        'single_molecule_burden_per_1000GE': round(mol_1k, 3),
        'dual_compartment_saliva_CH': {
            'wbc_DNA_fraction': round(w_wbc, 2),
            'matched_blood_reportable_per_1000_blood_GE': round(blood_rep_1k, 3),
            'dual_compartment_1000GE_single_mol_FP_pct': round(100.0 * dual_1mol_1kge_fp, 2),
        },
        'un_gated_panel': {
            'FP_poisson_ceiling_pct': round(100.0 * fp_pois, 2),
            'FP_NB_dispersion_range_pct': [round(100.0 * fp_nb_lo, 2), round(100.0 * fp_nb_hi, 2)],
            'MSK_tumour_sensitivity_pct': round(100.0 * s_naive_M, 2),
            'MSK_raw_cancer_positivity_pct': round(100.0 * raw_M, 2),
            'MSK_youden_J_pct': round(100.0 * yj_naive_M, 2),
        },
        'budget_optimised_gating': {
            'FP_budget_pct': round(100.0 * args.fp_budget, 2),
            'evaluated_FP_pct': round(100.0 * fp_opt, 2),
            'MSK_sensitivity_pct': round(100.0 * s_opt_M, 2),
            'MSK_youden_J_pct': round(100.0 * yj_opt_M, 2),
            'TCGA_holdout_sensitivity_pct': round(100.0 * s_opt_T, 2),
            'TCGA_holdout_youden_J_pct': round(100.0 * yj_opt_T, 2),
            'recommended_VAF_gates_pct': {u: round(100.0 * v, 4) for u, v in sorted(tau_opt.items())},
        },
        'mrd_high_risk_hotspots_at_GE': {
            'input_GE': args.mrd_ge,
            'bespoke_2_of_L_design': {
                'tracked_private_loci_L': L_mrd,
                'target_ctDNA_VAF_pct': round(100.0 * args.mrd_ctdna_vaf, 4),
                'expected_background_coincidence_pct': round(100.0 * fp_2ofL, 5),
                'analytical_MRD_sensitivity_pct': round(100.0 * sens_2ofL, 2),
            },
            'top_background_sites': [
                {'site': lbl, 'coincidence_pct': round(100.0 * pc, 1)}
                for pc, lbl in snv_rows[:5]
            ],
        },
    }

    if args.score_variants is not None:
        u_to_idx = {u_k: i_k for i_k, u_k in enumerate(allu)}
        in_panel_mask = np.array([u_k in panel_unit_set for u_k in allu], dtype=bool)
        v_max_grid = 0.50 if args.specimen == 'swab' else 0.25
        cna_sig_grid = None if args.specimen != 'swab' else sig_shed
        v_grid, _, d_lam_sm, d_lam_true, p_tum_bin = build_llr_vaf_grid(
            L_base, mol_base, k_eff=k_eff, lod=args.lod, v_max=v_max_grid,
            exposure_mult=args.exposure_mult, med_shed=med_shed, sig_shed=cna_sig_grid, n_oral=N_ORAL,
        )

        bf_prefix = 'bf_msk_' if args.scoring_prior == 'locked_msk' else 'bf_atlas_'
        ctx_bf = {}
        norm_tri_p = {}
        for u_k in allu:
            g_k = u_k.split(':')[0]
            keys_u, ps_u = [], []
            for short_k, grp_nm in MOTIF_COLUMNS:
                ctx_bf[(g_k, grp_nm)] = float(ref_df.loc[u_k, f'{bf_prefix}{short_k}'])
                p_val = float(ref_df.loc[u_k, f'norm_p_{short_k}'])
                if p_val > 0:
                    keys_u.append(grp_nm)
                    ps_u.append(p_val)
            if ps_u:
                ps_arr = np.array(ps_u, dtype=float)
                norm_tri_p[u_k] = (np.array(keys_u, dtype=object), ps_arr / ps_arr.sum())

        prev_msk_arr = ref_df['prev_MSK'].fillna(0.0).to_numpy(dtype=float)
        prev_tcga_arr = ref_df['prev_TCGA'].fillna(0.0).to_numpy(dtype=float)
        prev_all_arr = ref_df['prev'].fillna(0.0).to_numpy(dtype=float)
        if args.scoring_prior == 'locked_msk':
            p_prior = np.maximum(prev_msk_arr, 0.002)
            cand_base = prev_msk_arr >= 0.015
        else:
            p_prior = np.maximum(prev_all_arr, 0.002)
            cand_base = (
                (prev_all_arr >= 0.015)
                | (prev_tcga_arr >= 0.015)
                | (prev_msk_arr >= 0.015)
                | (ref_df['tier'].to_numpy() == 'Tier A')
            )
        cand_mask = cand_base & in_panel_mask
        ratio_mat = np.where(cand_mask[:, None], (p_prior[:, None] * p_tum_bin[None, :]) / d_lam_sm, 0.0)

        rng_eval = np.random.default_rng(42)
        null_tr = simulate_null_llr(
            allu, ratio_mat, d_lam_sm, v_grid, norm_tri_p, ctx_bf, np.random.default_rng(2026),
            n_mc=200000, active_mask=in_panel_mask,
        )
        null_pois = simulate_null_llr(
            allu, ratio_mat, d_lam_true, v_grid, norm_tri_p, ctx_bf, rng_eval,
            n_mc=200000, active_mask=in_panel_mask,
        )
        null_gp = simulate_null_llr(
            allu, ratio_mat, d_lam_true, v_grid, norm_tri_p, ctx_bf, rng_eval,
            n_mc=200000, r_gamma=r_hi, active_mask=in_panel_mask,
        )
        thr_1 = float(np.quantile(null_tr, 0.99))
        thr_5 = float(np.quantile(null_tr, 0.95))
        thr_4p5 = float(np.quantile(null_tr, 0.955))

        var_records = []
        best_by_unit = {}
        raw_spec = args.score_variants.strip()
        if raw_spec and raw_spec.upper() != 'NONE':
            for tok in [t_s.strip() for t_s in raw_spec.split(',') if t_s.strip()]:
                parts = tok.split(':')
                if len(parts) < 3:
                    raise SystemExit(f'Invalid --score-variants item {tok!r}; expected GENE:CLASS:VAF[:TRI]')
                g_in = parts[0].strip()
                cls_raw = parts[1].strip().lower()
                cls_in = VARIANT_CLASS_ALIASES.get(cls_raw, parts[1].strip())
                vaf_in = float(parts[2].strip())
                tri_in = parts[3].strip() if len(parts) >= 4 else None
                u_in = f'{g_in}:{cls_in}'
                if u_in not in u_to_idx:
                    raise SystemExit(f'Unknown reportable unit {u_in!r}')
                if genes_mode != 'ALL' and u_in not in panel_unit_set:
                    raise SystemExit(f'Variant unit {u_in!r} is outside requested --genes {args.genes}')
                idx_u = u_to_idx[u_in]
                mgrp_in = parse_cli_motif_group(tri_in)
                bf_val = ctx_bf.get((g_in, mgrp_in), 1.0) if mgrp_in else 1.0
                active_u = bool(ratio_mat[idx_u].max() > 0)
                if vaf_in >= args.lod and active_u:
                    b_ix = int(np.clip(np.searchsorted(v_grid, vaf_in, side='right') - 1, 0, len(v_grid) - 1))
                    llr_i = float(np.log1p(ratio_mat[idx_u, b_ix] * bf_val))
                    u_status = 'scored'
                elif not active_u:
                    llr_i = 0.0
                    u_status = 'excluded_below_prevalence_prior'
                else:
                    llr_i = 0.0
                    u_status = 'below_analytical_LoD'
                var_records.append({
                    'unit': u_in,
                    'vaf_pct': round(100.0 * vaf_in, 4),
                    'trinucleotide_or_motif': tri_in if tri_in else 'unspecified (BF_ctx=1.0)',
                    'context_BF': round(bf_val, 3),
                    'unit_status': u_status,
                    'unit_LLR_contribution': round(llr_i, 4),
                })
                if u_in not in best_by_unit or llr_i > best_by_unit[u_in]:
                    best_by_unit[u_in] = llr_i

        t_llr = float(sum(best_by_unit.values()))
        p_pois = float(((null_pois >= t_llr).sum() + 1.0) / (len(null_pois) + 1.0)) if t_llr > 0 else 1.0
        p_gp = float(((null_gp >= t_llr).sum() + 1.0) / (len(null_gp) + 1.0)) if t_llr > 0 else 1.0
        summary['single_sample_bayesian_llr_report'] = {
            'scoring_prior': args.scoring_prior,
            'paired_lcWGS_CNA_status': args.cna_status,
            'composite_T_LLR_score': round(t_llr, 4),
            'calibrated_thresholds': {
                'FP_le_1pct_gate': round(thr_1, 4),
                'FP_le_5pct_gate': round(thr_5, 4),
                'multimodal_SNV_4p5pct_gate': round(thr_4p5, 4),
            },
            'empirical_null_p_value_poisson': round(p_pois, 6),
            'empirical_null_p_value_heavy_tail_NB': round(p_gp, 6),
            'exceeds_FP_le_1pct_threshold': bool(t_llr > thr_1),
            'exceeds_FP_le_5pct_threshold': bool(t_llr > thr_5),
            'exceeds_multimodal_FP_le_5pct_rule': (
                None if args.cna_status == 'not_assayed' else bool((t_llr > thr_4p5) or (args.cna_status == 'positive'))
            ),
            'variant_breakdown': var_records,
        }

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
