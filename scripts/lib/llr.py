"""Shared helpers for 96-channel trinucleotide context resolution, empirical Bayes motif weights, and Bayesian LLR simulation."""
import numpy as np
from scipy import stats
from core import dilute

COMP_TABLE = str.maketrans('ACGT', 'TGCA')

MOTIF_GROUPS = [
    'APOBEC (TCW>T/G)',
    'Aging CpG>TpG (NCG>T)',
    'C>A transversion',
    'Other SNV',
    'Indel_or_MNV',
]

VARIANT_CLASS_ALIASES = {
    'promoter': 'promoter',
    'prom': 'promoter',
    'tertp': 'promoter',
    'trunc': 'trunc',
    'truncating': 'trunc',
    'nonsense': 'trunc',
    'frameshift': 'trunc',
    'splice': 'trunc',
    'mis': 'mis',
    'missense': 'mis',
    'inframe_indel': 'mis',
    'hotspot': 'hotspot',
    'hs': 'hotspot',
}


def revcomp_seq(seq_str):
    return seq_str.translate(COMP_TABLE)[::-1]


def norm_tri_channel(ref3, alt_base):
    if ref3[1] in ('C', 'T'):
        return f'{ref3}>{alt_base}'
    return f'{revcomp_seq(ref3)}>{revcomp_seq(alt_base)}'


def make_tx_by_gene(tx_dict):
    return {
        ('CDKN2A' if k == 'CDKN2A.p16INK4a' else ('CDKN2A_ARF' if k == 'CDKN2A.p14arf' else k)): v
        for k, v in tx_dict.items()
    }


def build_tri_resolver(tx_dict, normal_df):
    tx_by_gene = make_tx_by_gene(tx_dict)
    tert_tri_map = normal_df[normal_df.impact == 'Promoter_hotspot'].groupby('pos')['tri'].first().to_dict()

    def resolve_cancer_tri(row):
        if row['ref'] not in ('A', 'C', 'G', 'T') or row['alt'] not in ('A', 'C', 'G', 'T'):
            return 'INDEL'
        if row['impact'] == 'Promoter_hotspot':
            return str(tert_tri_map.get(int(row['pos']), 'CCC>T'))
        info = tx_by_gene.get(row['gene'])
        if not info:
            return 'OTHER'
        pos = int(row['pos'])
        for (st, en), seq in zip(info['cds'], info['seqs']):
            if st - 2 <= pos <= en + 2:
                idx = pos - (st - 3)
                if 1 <= idx <= len(seq) - 2 and seq[idx] == row['ref']:
                    return norm_tri_channel(seq[idx - 1 : idx + 2], row['alt'])
                ridx = (en + 3) - pos
                if 1 <= ridx <= len(seq) - 2 and revcomp_seq(seq[ridx]) == row['ref']:
                    return norm_tri_channel(revcomp_seq(seq[ridx - 1 : ridx + 2]), row['alt'])
        return 'OTHER'

    return resolve_cancer_tri, tert_tri_map


def mut_motif_group(tri):
    """Map a 96-channel pyrimidine trinucleotide string (or motif / Indel tag) to one of the 5 motif groups."""
    if tri in MOTIF_GROUPS:
        return tri
    if not isinstance(tri, str) or len(tri) != 5 or '>' not in tri:
        return 'Indel_or_MNV'
    ctx, alt = tri[:3], tri[4]
    if ctx in ('TCA', 'TCT') and alt in ('T', 'G'):
        return 'APOBEC (TCW>T/G)'
    if ctx[1] == 'C' and ctx[2] == 'G' and alt == 'T':
        return 'Aging CpG>TpG (NCG>T)'
    if ctx[1] == 'C' and alt == 'A':
        return 'C>A transversion'
    return 'Other SNV'


def parse_cli_motif_group(tri_spec):
    """Parse an optional CLI trinucleotide or motif shorthand into one of the 5 motif groups."""
    if not isinstance(tri_spec, str) or not tri_spec.strip():
        return None
    ts = tri_spec.strip().upper()
    if ts in ('APOBEC', 'TCW>T', 'TCW>G', 'TCW>T/G'):
        return 'APOBEC (TCW>T/G)'
    if ts in ('CPG', 'NCG>T', 'CPG>TPG'):
        return 'Aging CpG>TpG (NCG>T)'
    if ts in ('C>A', 'CTOA'):
        return 'C>A transversion'
    if ts in ('INDEL', 'MNV', 'INDEL_OR_MNV', 'DEL', 'INS'):
        return 'Indel_or_MNV'
    if ts in ('OTHER', 'OTHER_SNV'):
        return 'Other SNV'
    if len(ts) == 5 and '>' in ts:
        ref3, alt1 = ts[:3], ts[4]
        if all(ch in 'ACGT' for ch in ref3) and alt1 in 'ACGT':
            return mut_motif_group(norm_tri_channel(ref3, alt1))
    return 'Other SNV'


def build_context_bf(tumour_rep_df, normal_rep_df, prior_w=8.0, clip_bounds=(0.70, 2.34)):
    """Within-gene conditional Bayes factor P(motif | OSCC, g) / P(motif | Normal, g) across 5 motif classes,
    shrunk toward within-gene normal spectrum with Dirichlet prior weight alpha0 = 8 (bounded in [0.70, 2.34])."""
    sub_m = tumour_rep_df.copy()
    sub_m['mgrp'] = sub_m['tri_key'].map(mut_motif_group)
    n_sub = normal_rep_df.copy()
    n_sub['mgrp'] = n_sub['tri_key'].map(mut_motif_group)
    bf_map = {}
    for g in sorted(set(sub_m['gene']) | set(n_sub['gene'])):
        gm = sub_m[sub_m['gene'] == g]['mgrp'].value_counts()
        gn = n_sub[n_sub['gene'] == g]['mgrp'].value_counts()
        tm = float(gm.sum())
        tn = float(gn.sum())
        if tm < 5 or tn < 10:
            continue
        for grp in MOTIF_GROUPS:
            p_n = (gn.get(grp, 0) + 1.0) / (tn + len(MOTIF_GROUPS))
            p_m = (gm.get(grp, 0) + prior_w * p_n) / (tm + prior_w)
            raw_bf = p_m / p_n
            bf_map[(g, grp)] = float(np.clip(raw_bf, clip_bounds[0], clip_bounds[1])) if clip_bounds is not None else float(raw_bf)
    return bf_map


def extract_normal_tri_probs(normal_df):
    """Return reportable normal subset and per-unit trinucleotide channel probability arrays."""
    n_rep = normal_df[normal_df.reportable].copy()
    n_rep['tri_key'] = np.where(n_rep['type'] == 'snv', n_rep['tri'].astype(str), 'INDEL')
    probs_by_u = {}
    for u_k, g_df in n_rep.groupby('unit'):
        vc = g_df['tri_key'].value_counts(normalize=True)
        probs_by_u[u_k] = (vc.index.to_numpy(), vc.to_numpy())
    return n_rep, probs_by_u


def build_llr_vaf_grid(
    L_base,
    mol_base,
    k_eff=30,
    lod=0.0002,
    v_max=0.25,
    n_bins=160,
    exposure_mult=1.0,
    c_smooth=0.65,
    alpha_smooth=1.5,
    med_shed=0.0065,
    sig_shed=None,
    n_oral=1042,
):
    """Construct geometric VAF bin grid, smoothed/unsmoothed background bin rates, and tumour shedding bin probabilities."""
    v_grid = np.geomspace(lod, v_max, n_bins)
    L_fine = dilute(L_base, k_eff, grid=list(v_grid), mol=mol_base)
    if exposure_mult != 1.0:
        L_fine = L_fine * exposure_mult

    pseudo_curve = (c_smooth / n_oral) * (lod / v_grid) ** alpha_smooth
    lam_sm = L_fine.to_numpy() + pseudo_curve[None, :]
    d_lam_sm = np.empty_like(lam_sm)
    d_lam_sm[:, :-1] = np.maximum(lam_sm[:, :-1] - lam_sm[:, 1:], 1e-10)
    d_lam_sm[:, -1] = np.maximum(lam_sm[:, -1], 1e-10)

    lam_true = L_fine.to_numpy()
    d_lam_true = np.empty_like(lam_true)
    d_lam_true[:, :-1] = np.maximum(lam_true[:, :-1] - lam_true[:, 1:], 0.0)
    d_lam_true[:, -1] = np.maximum(lam_true[:, -1], 0.0)

    sig_s = np.log(2.2 / 0.17) / (2 * 0.6745) if sig_shed is None else sig_shed
    mu_s = np.log(med_shed)
    surv_tum = 1.0 - stats.norm.cdf((np.log(v_grid) - mu_s) / sig_s)
    p_tum_bin = np.empty_like(v_grid)
    p_tum_bin[:-1] = np.maximum(surv_tum[:-1] - surv_tum[1:], 1e-12)
    p_tum_bin[-1] = np.maximum(surv_tum[-1], 1e-12)
    return v_grid, L_fine, d_lam_sm, d_lam_true, p_tum_bin


def simulate_null_llr(
    units,
    ratio_ub,
    d_lam_mat,
    v_grid,
    norm_tri_probs,
    ctx_bf,
    rng,
    n_mc=200000,
    use_ctx=True,
    agg_mode='sum',
    r_gamma=None,
    active_mask=None,
    patch1_units=None,
    k_eff=30,
):
    """Monte Carlo Poisson / gamma-Poisson shared-frailty null oral-rinse T_LLR simulator."""
    scores = np.zeros(n_mc, dtype=float)
    track_patch1 = patch1_units is not None
    p1_ta = np.zeros(n_mc, dtype=float) if track_patch1 else None
    tot_u = d_lam_mat.sum(axis=1)
    eta = None if r_gamma is None else rng.gamma(shape=r_gamma, scale=1.0 / r_gamma, size=n_mc)

    for i_u, u in enumerate(units):
        if active_mask is not None and not active_mask[i_u]:
            continue
        lu = float(tot_u[i_u])
        is_ta = track_patch1 and (u in patch1_units)
        if lu <= 1e-12 or ((not is_ta) and ratio_ub[i_u].max() <= 0):
            continue
        cnts = rng.poisson(lu, size=n_mc) if eta is None else rng.poisson(lu * eta)
        total_draws = int(cnts.sum())
        if total_draws == 0:
            continue
        person_ids = np.repeat(np.arange(n_mc), cnts)
        bins = rng.choice(len(v_grid), size=total_draws, p=d_lam_mat[i_u] / lu)
        if is_ta:
            in_p1 = rng.random(total_draws) < (1.0 / float(k_eff))
            if in_p1.any():
                np.maximum.at(p1_ta, person_ids[in_p1], float(k_eff) * v_grid[bins[in_p1]])
        if ratio_ub[i_u].max() > 0:
            r_vals = ratio_ub[i_u, bins].copy()
            if use_ctx and u in norm_tri_probs:
                g_nm = u.split(':')[0]
                t_keys, t_ps = norm_tri_probs[u]
                t_bfs = np.array([ctx_bf.get((g_nm, mut_motif_group(tk)), 1.0) for tk in t_keys])
                r_vals = r_vals * rng.choice(t_bfs, size=total_draws, p=t_ps)
            if agg_mode == 'max':
                np.maximum.at(scores, person_ids, np.log1p(r_vals))
            else:
                np.add.at(scores, person_ids, np.log1p(r_vals))
    return (scores, p1_ta) if track_patch1 else scores
