# Oral leukoplakia and Fanconi anaemia brush concordance, multi-locus MRD design, and clinical subsite/exposure PPV
import sys
sys.path.insert(0, 'scripts/lib')
import json
import numpy as np
import pandas as pd
from annot import load_tcga_mc3
from scipy import stats
from core import (
    DX_TOTAL_ORAL,
    GRID,
    N_ORAL,
    Signal,
    dilute,
    evaluate,
    gene_or_prom_dx,
    hotspots,
    optimise,
    platform_unit_prevalence,
    tumour_units,
    unit_lambda,
    unit_molec,
)


def run_opmd_and_mrd_subgroups():
    pd.set_option('display.width', 250)

    n = pd.read_pickle('work/normal_cls.pkl')
    M = pd.read_pickle('work/cancer_cls.pkl')
    S = pd.read_pickle('work/cancer_samples.pkl')
    unit_lr_df = pd.read_csv('results/unit_likelihood_ratios.tsv', sep='\t', index_col=0)
    site_mrd_df = pd.read_csv('results/mrd_site_coincidence.tsv', sep='\t')

    oralM = sorted(S[(S.cohort == 'MSK') & S.oral].sid)
    oralT = sorted(S[(S.cohort == 'TCGA') & S.oral].sid)
    oral_all = sorted(set(oralM) | set(oralT))

    # ---------- Oral leukoplakia and Fanconi anaemia brush concordance ----------
    opmd_rows = []

    # Poell et al. 2023 paired oral leukoplakia brush vs FFPE biopsy (n = 49 brush calls)
    poell = pd.read_csv('data/ext_assays/poell2023/saliva_maf.tsv', sep='\t')
    ol = poell[poell.site == 'oral leukoplakia brush'].copy()
    ol['in_brush'] = ol.MAF_saliva.notna() & (ol.MAF_saliva.astype(str) != 'ND')
    ol['in_biopsy'] = ol.MAF_tumour.notna() & (ol.MAF_tumour.astype(str) != 'ND')
    ol_b = ol[ol.in_brush].copy()

    TIER_GENE_GROUP = {
        'CDKN2A': 'Tier A genes (CDKN2A/CASP8/HRAS/FBXW7/PIK3CA)',
        'CASP8': 'Tier A genes (CDKN2A/CASP8/HRAS/FBXW7/PIK3CA)',
        'HRAS': 'Tier A genes (CDKN2A/CASP8/HRAS/FBXW7/PIK3CA)',
        'FBXW7': 'Tier A genes (CDKN2A/CASP8/HRAS/FBXW7/PIK3CA)',
        'PIK3CA': 'Tier A genes (CDKN2A/CASP8/HRAS/FBXW7/PIK3CA)',
        'TP53': 'Intermediate drivers (TP53/KMT2D/PTEN)',
        'KMT2D': 'Intermediate drivers (TP53/KMT2D/PTEN)',
        'PTEN': 'Intermediate drivers (TP53/KMT2D/PTEN)',
        'NOTCH1': 'Field-colonising genes (NOTCH1/FAT1)',
        'FAT1': 'Field-colonising genes (NOTCH1/FAT1)',
    }
    ol_b['gene_group'] = ol_b['gene'].map(TIER_GENE_GROUP)

    for grp_nm, g_df in ol_b.groupby('gene_group'):
        n_tot = len(g_df)
        n_conc = int(g_df['in_biopsy'].sum())
        n_disc = n_tot - n_conc
        opmd_rows.append(dict(
            cohort='Poell 2023 (paired leukoplakia brush vs biopsy)',
            category=grp_nm,
            n_total_calls=n_tot,
            n_lesion_concordant=n_conc,
            n_field_discordant=n_disc,
            concordant_rate=n_conc / n_tot,
            discordant_field_rate=n_disc / n_tot,
            detail='; '.join(f"{g}:{int((s['in_biopsy']).sum())}/{len(s)}" for g, s in g_df.groupby('gene')),
        ))

    ta_sub = ol_b[ol_b['gene_group'].str.startswith('Tier A')]
    fc_sub = ol_b[ol_b['gene_group'].str.startswith('Field-colonising')]
    or_poell, p_poell = stats.fisher_exact([
        [int(ta_sub['in_biopsy'].sum()), int((~ta_sub['in_biopsy']).sum())],
        [int(fc_sub['in_biopsy'].sum()), int((~fc_sub['in_biopsy']).sum())],
    ])
    print('--- Oral leukoplakia and Fanconi anaemia brush concordance ---')
    print(f'Poell 2023 leukoplakia brush lesion-concordance: Tier A = {int(ta_sub.in_biopsy.sum())}/{len(ta_sub)} ({100*ta_sub.in_biopsy.mean():.1f}%) vs NOTCH1/FAT1 = {int(fc_sub.in_biopsy.sum())}/{len(fc_sub)} ({100*fc_sub.in_biopsy.mean():.1f}%), OR = {or_poell:.2f}, Fisher P = {p_poell:.4f}')

    # Unit-level Tier A and SNV-only concordance checks on Poell et al. 2023 paired leukoplakia brushes
    ol_b['is_indel'] = ol_b['mutation'].astype(str).str.contains(r'fs|del|dup|ins', regex=True)
    ol_b['is_unit_tierA'] = (
        ol_b['gene_group'].str.startswith('Tier A')
        & (~((ol_b['gene'] == 'CASP8') & (ol_b['mutation'] == 'p.Glu170del')))
        & (~((ol_b['gene'] == 'FBXW7') & (ol_b['mutation'] == 'p.Arg367*')))
    )
    ta_u_sub = ol_b[ol_b['is_unit_tierA']]
    or_poell_u, p_poell_u = stats.fisher_exact([
        [int(ta_u_sub['in_biopsy'].sum()), int((~ta_u_sub['in_biopsy']).sum())],
        [int(fc_sub['in_biopsy'].sum()), int((~fc_sub['in_biopsy']).sum())],
    ])
    ta_snv_sub = ol_b[ol_b['gene_group'].str.startswith('Tier A') & (~ol_b['is_indel'])]
    fc_snv_sub = ol_b[ol_b['gene_group'].str.startswith('Field-colonising') & (~ol_b['is_indel'])]
    or_poell_snv, p_poell_snv = stats.fisher_exact([
        [int(ta_snv_sub['in_biopsy'].sum()), int((~ta_snv_sub['in_biopsy']).sum())],
        [int(fc_snv_sub['in_biopsy'].sum()), int((~fc_snv_sub['in_biopsy']).sum())],
    ])
    ol_b['bvaf_num'] = pd.to_numeric(ol_b['MAF_saliva'], errors='coerce').fillna(0.0)
    ol_b['meets_biopsy_lod'] = np.where(ol_b['is_indel'], ol_b['bvaf_num'] >= 10.0, ol_b['bvaf_num'] >= 5.0)
    ta_bx_sub = ol_b[ol_b['gene_group'].str.startswith('Tier A') & ol_b['meets_biopsy_lod']]
    fc_bx_sub = ol_b[ol_b['gene_group'].str.startswith('Field-colonising') & ol_b['meets_biopsy_lod']]
    or_poell_bx, p_poell_bx = stats.fisher_exact([
        [int(ta_bx_sub['in_biopsy'].sum()), int((~ta_bx_sub['in_biopsy']).sum())],
        [int(fc_bx_sub['in_biopsy'].sum()), int((~fc_bx_sub['in_biopsy']).sum())],
    ])
    for sens_cat, s_df, sens_note in [
        ('Unit-level Tier A reportable calls (excl. CASP8 in-frame del & FBXW7:trunc)', ta_u_sub, f'vs NOTCH1/FAT1 {int(fc_sub.in_biopsy.sum())}/{len(fc_sub)}: OR={or_poell_u:.2f}, Fisher P={p_poell_u:.4f}'),
        ('Tier A SNVs/splice only (excl. indels; FFPE 5% SNV cutoff)', ta_snv_sub, f'vs NOTCH1/FAT1 SNVs {int(fc_snv_sub.in_biopsy.sum())}/{len(fc_snv_sub)}: OR={or_poell_snv:.2f}, Fisher P={p_poell_snv:.4f}'),
        ('Field-colonising NOTCH1/FAT1 SNVs/nonsense only (excl. indels)', fc_snv_sub, 'Matched SNV-only comparator for FFPE 5% SNV vs 10% indel cutoff'),
        ('Tier A brush calls above FFPE biopsy LoD (>=5% SNV, >=10% indel)', ta_bx_sub, f'vs NOTCH1/FAT1 >=biopsy LoD {int(fc_bx_sub.in_biopsy.sum())}/{len(fc_bx_sub)}: OR={or_poell_bx:.2f}, Fisher P={p_poell_bx:.4f}'),
        ('Field-colonising NOTCH1/FAT1 brush calls above FFPE biopsy LoD (>=5% SNV, >=10% indel)', fc_bx_sub, 'Restricted to brush calls exceeding matched FFPE biopsy reporting threshold'),
    ]:
        nt_s = len(s_df)
        nc_s = int(s_df['in_biopsy'].sum())
        opmd_rows.append(dict(
            cohort='Poell 2023 sensitivity checks (paired leukoplakia brush vs biopsy)',
            category=sens_cat,
            n_total_calls=nt_s,
            n_lesion_concordant=nc_s,
            n_field_discordant=nt_s - nc_s,
            concordant_rate=nc_s / nt_s,
            discordant_field_rate=(nt_s - nc_s) / nt_s,
            detail=sens_note,
        ))
    print(f'Poell 2023 unit-level Tier A = {int(ta_u_sub.in_biopsy.sum())}/{len(ta_u_sub)} ({100*ta_u_sub.in_biopsy.mean():.1f}%, P = {p_poell_u:.4f}); SNV-only = {int(ta_snv_sub.in_biopsy.sum())}/{len(ta_snv_sub)} ({100*ta_snv_sub.in_biopsy.mean():.1f}%) vs {int(fc_snv_sub.in_biopsy.sum())}/{len(fc_snv_sub)} ({100*fc_snv_sub.in_biopsy.mean():.1f}%, P = {p_poell_snv:.4f})')

    # Fanconi anaemia normal-appearing mucosa brushes vs visible lesion brushes (Poell et al. 2023)
    fa_rows = []
    for fa_site, lbl in [
        ('FA normal-appearing mucosa brush (pooled standard sites)', 'Poell 2023 FA normal-appearing mucosa brush'),
        ('FA visible lesion brush', 'Poell 2023 FA visible lesion brush'),
    ]:
        sub_fa = poell[(poell.site == fa_site) & poell.gene.notna()].copy()
        n_tot = len(sub_fa)
        n_ta = int(sub_fa['gene'].isin({'CDKN2A', 'CASP8', 'HRAS', 'FBXW7', 'PIK3CA'}).sum())
        fa_rows.append(dict(
            cohort=lbl,
            assay_cutoff='Called brush mutations (>=2.5% VAF)',
            n_total_calls=n_tot,
            n_TierA_calls=n_ta,
            n_non_TierA_calls=n_tot - n_ta,
            TierA_call_share=n_ta / max(n_tot, 1),
            non_TierA_call_share=(n_tot - n_ta) / max(n_tot, 1),
            gene_breakdown='; '.join(f'{k}:{v}' for k, v in sub_fa['gene'].value_counts().items()),
        ))
    fa_df = pd.DataFrame(fa_rows)
    fa_df.to_csv('results/fa_mucosa_vs_lesion.tsv', sep='\t', index=False)

    # Wils et al. 2025 longitudinal oral leukoplakia biopsies (71 biopsies across 21 transforming patients)
    w2 = pd.read_excel('data/ext_assays/wils2025/PATH-267-155-s005.xlsx', sheet_name='Table S2', header=2)
    w2 = w2[w2['Sample'].notna()].copy()
    w2['is_carcinoma'] = w2['Sample'].astype(str).str.contains('-C-')
    w2['pid'] = w2['Sample'].astype(str).str.extract(r'(OL-\d+)')
    w2['mut_id'] = w2['pid'] + '|' + w2['hugoSymbol'].astype(str) + '|' + w2['POS'].astype(str) + '|' + w2['ALT'].astype(str)
    carc_muts = set(w2[w2['is_carcinoma']]['mut_id'])
    l_wils = w2[~w2['is_carcinoma']].copy()
    l_wils['persists_to_OSCC'] = l_wils['mut_id'].isin(carc_muts)
    for g_nm in ['TP53', 'CDKN2A', 'HRAS', 'PIK3CA', 'CASP8', 'NOTCH1', 'FAT1', 'KMT2D']:
        sg = l_wils[l_wils['hugoSymbol'] == g_nm]
        if len(sg):
            n_c = int(sg['persists_to_OSCC'].sum())
            sg_dedup = sg.drop_duplicates(subset=['mut_id'])
            n_u_tot = len(sg_dedup)
            n_u_c = int(sg_dedup['persists_to_OSCC'].sum())
            opmd_rows.append(dict(
                cohort='Wils 2025 (longitudinal progressing leukoplakia biopsies -> OSCC)',
                category=f'{g_nm} in pre-malignant biopsies',
                n_total_calls=len(sg),
                n_lesion_concordant=n_c,
                n_field_discordant=len(sg) - n_c,
                concordant_rate=n_c / len(sg),
                discordant_field_rate=(len(sg) - n_c) / len(sg),
                detail=f'Deduplicated patient-mutations: {n_u_c}/{n_u_tot} ({100*n_u_c/n_u_tot:.1f}%) across {sg.pid.nunique()}/21 patients; median VAF {100*pd.to_numeric(sg.VAF, errors="coerce").median():.1f}%',
            ))

    opmd_df = pd.DataFrame(opmd_rows)
    opmd_df.to_csv('results/opmd_and_fa_triage.tsv', sep='\t', index=False)

    # ---------- Sample-level paired SNV and somatic CNA validation (Poell 2023, Berger 2026, Wils 2025) ----------
    def cp_ci(x, nn):
        lo = float(stats.beta.ppf(0.025, x, nn - x + 1)) if x > 0 else 0.0
        hi = float(stats.beta.ppf(0.975, x + 1, nn - x)) if x < nn else 1.0
        return lo, hi

    w_xl = pd.ExcelFile('data/ext_assays/wils2025/PATH-267-155-s004.xlsx')
    tierA_wils_genes = {'CDKN2A', 'CASP8', 'HRAS', 'FBXW7', 'PIK3CA'}
    w_sample_records = []
    for sh in w_xl.sheet_names:
        if not sh.startswith('StudyID'):
            continue
        df_s = pd.read_excel('data/ext_assays/wils2025/PATH-267-155-s004.xlsx', sheet_name=sh)
        tc_col = 'tumour_content' if 'tumour_content' in df_s.columns else 'tumor_content'
        for sid_w, g_w in df_s.groupby('sample_id'):
            tc_val = float(pd.to_numeric(g_w[tc_col], errors='coerce').max())
            if tc_val <= 0.0:
                continue  # Exclude zero-tumour-content samples
            pos_rows = g_w[pd.to_numeric(g_w['alt_counts'], errors='coerce').fillna(0) > 0]
            mids_pos = list(pos_rows['mutation_id'].astype(str))
            cna_rows = g_w[~g_w['mutation_id'].astype(str).str.contains(r'p\.|splice|fs|\*', regex=True)]
            has_cna = any('Doubleloss' in m for m in mids_pos)
            for _, cr in cna_rows.iterrows():
                ac = pd.to_numeric(cr['alt_counts'], errors='coerce')
                maj = pd.to_numeric(cr['major_cn'], errors='coerce')
                min_c = pd.to_numeric(cr['minor_cn'], errors='coerce')
                if (pd.notna(ac) and ac > 0) or (pd.notna(maj) and maj != 2) or (pd.notna(min_c) and min_c != 2):
                    has_cna = True
            has_tierA_snv = any(
                any(m.startswith(tg) for tg in tierA_wils_genes) and ('Doubleloss' not in m) and ('Loss' not in m) and ('Gain' not in m)
                for m in mids_pos
            )
            w_sample_records.append(('-C-' in str(sid_w), has_tierA_snv, has_cna))

    df_w_cna = pd.DataFrame(w_sample_records, columns=['is_carcinoma', 'tierA_snv', 'somatic_cna'])

    cna_val_rows = []
    for coh_nm, modality, x_pos, n_tot in [
        ('Poell 2023 healthy control oral brushes', 'Somatic CNA (shallow lcWGS)', 0, 29),
        ('Berger 2026 non-Fanconi control oral brushes', 'Somatic CNA (genome-wide SNP array)', 0, 205),
        ('Combined non-cancer oral mucosal brushes (Poell + Berger)', 'Somatic CNA specificity benchmark', 0, 234),
    ]:
        lo, hi = cp_ci(x_pos, n_tot)
        cna_val_rows.append(dict(
            cohort_and_stratum=coh_nm,
            assay_modality=modality,
            n_positive=x_pos,
            n_total=n_tot,
            positive_rate=x_pos / n_tot,
            ci95_lo=lo,
            ci95_hi=hi,
        ))

    for is_c, str_nm in [
        (True, 'Wils 2025 invasive OSCC biopsies (12-gene panel without TERT + lcWGS, n=21)'),
        (False, 'Wils 2025 progressing dysplastic leukoplakia biopsies (cellularity >0, n=45)'),
    ]:
        sub_w = df_w_cna[df_w_cna['is_carcinoma'] == is_c]
        nn_w = int(len(sub_w))
        for mod_nm, ser_b in [
            ('Tier A small variants alone (CDKN2A/CASP8/HRAS/FBXW7/PIK3CA)', sub_w['tierA_snv']),
            ('Somatic CNAs alone (lcWGS)', sub_w['somatic_cna']),
            ('Multimodal Tier A small variants OR somatic CNAs', sub_w['tierA_snv'] | sub_w['somatic_cna']),
        ]:
            xp = int(ser_b.sum())
            lo, hi = cp_ci(xp, nn_w)
            cna_val_rows.append(dict(
                cohort_and_stratum=str_nm,
                assay_modality=mod_nm,
                n_positive=xp,
                n_total=nn_w,
                positive_rate=xp / nn_w,
                ci95_lo=lo,
                ci95_hi=hi,
            ))

    cna_val_df = pd.DataFrame(cna_val_rows)
    cna_val_df.to_csv('results/multimodal_cna_validation.tsv', sep='\t', index=False)
    print('\n--- Multimodal somatic CNA specificity and paired lesion validation ---')
    print(cna_val_df.round(4).to_string(index=False))

    # ---------- Multi-locus (m-of-L) tumour-informed MRD design and longitudinal saliva follow-up ----------
    ACGT = {'A', 'C', 'G', 'T'}
    Mo = M[M.sid.isin(oral_all) & M.nonsyn & M.ref.isin(ACGT) & M.alt.isin(ACGT)].copy()
    Mo['variant_key'] = Mo.chr.astype(str) + ':' + Mo.pos.astype(str) + ':' + Mo.ref + '>' + Mo.alt
    Mo = Mo.merge(site_mrd_df[['variant_key', 'n_oral_tumours', 'P_coincidence_1000GE', 'P_coincidence_3000GE', 'P_coincidence_10000GE']], on='variant_key')
    gene_tum_freq = Mo.groupby('gene')['sid'].nunique().to_dict()
    Mo['gene_tum_cnt'] = Mo['gene'].map(gene_tum_freq).fillna(0)

    # Empirical background call-row density per baited site-allele per GE across the MOESM3 panel span
    bed3 = pd.read_excel('data/lawson/sp/MOESM3.xlsx', sheet_name='Chromosome coordinates', header=1)
    BAIT_BP_EXACT = float((pd.to_numeric(bed3['end']) - pd.to_numeric(bed3['start'])).sum())
    mu_neutral_site = (len(n) / (DX_TOTAL_ORAL * BAIT_BP_EXACT)) / 3.0

    mc3 = load_tcga_mc3(set(oralT))
    mc3_oral = mc3[mc3['sample'].isin(set(oralT)) & mc3['reference'].isin(ACGT) & mc3['alt'].isin(ACGT)]
    NON_CODING_EFF = {'Silent', 'Intron', "3'UTR", "5'UTR", "3'Flank", "5'Flank", 'IGR', 'RNA'}
    mc3_nonsyn = mc3_oral[~mc3_oral['effect'].isin(NON_CODING_EFF)]
    tcga_tot_snv_cnt = mc3_nonsyn.groupby('sample').size().reindex(oralT).fillna(0).astype(int)
    tcga_panel_snv_cnt = Mo[Mo.sid.isin(set(oralT))].groupby('sid').size().reindex(oralT).fillna(0).astype(int)
    tcga_offpanel_cnt = np.maximum(tcga_tot_snv_cnt - tcga_panel_snv_cnt, 0)


    def prob_at_least_2(ps):
        """Probability that >=2 independent tracked loci are simultaneously detected."""
        k_len = len(ps)
        if k_len < 2:
            return 0.0
        p0 = float(np.prod(1.0 - ps))
        p1 = float(sum(ps[i] * np.prod(np.delete(1.0 - ps, i)) for i in range(k_len)))
        return max(0.0, 1.0 - p0 - p1)


    def mrd_ctdna_sens(loci_counts, D_ge, vaf_ct, m_req=1):
        """Analytical Poisson molecule sensitivity across tracked tumour loci at ctDNA fraction vaf_ct."""
        p_single = 1.0 - np.exp(-D_ge * vaf_ct)
        if m_req == 1:
            return float(np.mean([1.0 - (1.0 - p_single) ** max(int(k), 1) for k in loci_counts]))
        return float(np.mean([prob_at_least_2(np.full(int(k), p_single)) for k in loci_counts]))


    mrd_design_rows = []
    for D_ge, col_p in [(1000, 'P_coincidence_1000GE'), (3000, 'P_coincidence_3000GE'), (10000, 'P_coincidence_10000GE')]:
        p_neut = 1.0 - np.exp(-D_ge * mu_neutral_site)
        for coh_lbl, sids_list in [
            ('All OSCC (274-gene panel, n=492)', oral_all),
            ('TCGA WES (274-gene panel, n=310)', oralT),
            ('MSK-IMPACT (targeted panel, n=182)', oralM),
        ]:
            sub = Mo[Mo.sid.isin(set(sids_list))]
            by_pt = {}
            rec_pick_by_pt = {}
            for sid, g in sub.groupby('sid'):
                by_pt[sid] = np.sort(g[col_p].to_numpy())
                # Background-naive clinical hotspot choice: rank by OSCC recurrence count, then gene prevalence, then coordinate
                g_naive = g.sort_values(['n_oral_tumours', 'gene_tum_cnt', 'pos'], ascending=[False, False, True])
                rec_pick_by_pt[sid] = float(g_naive.iloc[0][col_p])

            sids_1 = sorted(by_pt.keys())
            pts_1 = [by_pt[s] for s in sids_1]
            pts_2 = [v for v in pts_1 if len(v) >= 2]

            w1 = np.array([v[-1] for v in pts_1])
            r1 = np.array([rec_pick_by_pt[s] for s in sids_1])
            any_all = np.array([1.0 - float(np.prod(1.0 - v)) for v in pts_1])
            two_all = np.array([prob_at_least_2(v) for v in pts_2])
            b1 = np.array([v[0] for v in pts_1])
            b2_2 = np.array([prob_at_least_2(v[:2]) for v in pts_2])
            b2_3 = np.array([prob_at_least_2(v[:3]) for v in pts_2])

            for strat, arr, k_cnts, m_req in [
                ('1-locus: highest-background driver SNV (worst-case)', w1, [1] * len(pts_1), 1),
                ('1-locus: most recurrent OSCC hotspot SNV (background-naive)', r1, [1] * len(pts_1), 1),
                ('All panel SNVs: unranked >=1 hit positive', any_all, [len(v) for v in pts_1], 1),
                ('All panel SNVs: unranked >=2 hits positive', two_all, [len(v) for v in pts_2], 2),
                ('1-locus: background-minimised panel SNV', b1, [1] * len(pts_1), 1),
                ('2-of-2 co-detection: background-minimised panel SNVs', b2_2, [2] * len(pts_2), 2),
                ('2-of-3 co-detection: background-minimised panel SNVs', b2_3, [min(3, len(v)) for v in pts_2], 2),
            ]:
                mrd_design_rows.append(dict(
                    input_GE=D_ge,
                    cohort=coh_lbl,
                    strategy=strat,
                    n_eligible_patients=len(arr),
                    frac_FP_gt_5pct=float((arr > 0.05).mean()),
                    frac_FP_gt_1pct=float((arr > 0.01).mean()),
                    mean_patient_FP=float(arr.mean()),
                    median_patient_FP=float(np.median(arr)),
                    sens_ctDNA_0p01pct=mrd_ctdna_sens(k_cnts, D_ge, 0.0001, m_req),
                    sens_ctDNA_0p02pct=mrd_ctdna_sens(k_cnts, D_ge, 0.0002, m_req),
                    sens_ctDNA_0p05pct=mrd_ctdna_sens(k_cnts, D_ge, 0.0005, m_req),
                ))

        # Exome-wide bespoke >=2-of-L tracking on TCGA WES (L in {2, 3, 8, 12}; combining panel + private coding SNVs)
        sub_t = Mo[Mo.sid.isin(set(oralT))]
        by_pt_t = {sid: np.sort(g[col_p].to_numpy()) for sid, g in sub_t.groupby('sid')}
        for L_loc in (2, 3, 8, 12):
            wes_fp, wes_k = [], []
            for sid in oralT:
                p_list = list(by_pt_t.get(sid, [])) + [p_neut] * int(tcga_offpanel_cnt.loc[sid])
                if len(p_list) >= 2:
                    ps_sorted = np.sort(np.array(p_list))[:L_loc]
                    wes_fp.append(prob_at_least_2(ps_sorted))
                    wes_k.append(len(ps_sorted))
            wes_arr = np.array(wes_fp)
            mrd_design_rows.append(dict(
                input_GE=D_ge,
                cohort='TCGA full WES bespoke (panel + private coding SNVs, n=310)',
                strategy=f'2-of-{L_loc} co-detection: exome-wide background-minimised SNVs',
                n_eligible_patients=len(wes_arr),
                frac_FP_gt_5pct=float((wes_arr > 0.05).mean()),
                frac_FP_gt_1pct=float((wes_arr > 0.01).mean()),
                mean_patient_FP=float(wes_arr.mean()),
                median_patient_FP=float(np.median(wes_arr)),
                sens_ctDNA_0p01pct=mrd_ctdna_sens(wes_k, D_ge, 0.0001, 2),
                sens_ctDNA_0p02pct=mrd_ctdna_sens(wes_k, D_ge, 0.0002, 2),
                sens_ctDNA_0p05pct=mrd_ctdna_sens(wes_k, D_ge, 0.0005, 2),
            ))

    mrd_df = pd.DataFrame(mrd_design_rows)
    mrd_df.to_csv('results/multilocus_mrd_design.tsv', sep='\t', index=False)
    print(f'\n--- Multi-locus MRD co-detection summary (bait={int(BAIT_BP_EXACT):,} bp, mu_neutral={mu_neutral_site:.3e}/GE) ---')
    print(mrd_df[mrd_df.input_GE.isin([3000, 10000]) & mrd_df.cohort.isin(['All OSCC (274-gene panel, n=492)', 'TCGA full WES bespoke (panel + private coding SNVs, n=310)'])].round(5).to_string(index=False))

    # Variant-class MRD coincidence breakdown across all OSCC coding + promoter SNVs (including synonymous SNVs)
    dx_map = gene_or_prom_dx(n)
    n_snv = n[(n['type'] == 'snv') & n['ref'].isin(ACGT) & n['mut'].isin(ACGT)].copy()
    n_snv['vkey'] = n_snv['chr'].astype(str) + ':' + n_snv['pos'].astype(str) + ':' + n_snv['ref'] + '>' + n_snv['mut']
    norm_site_mol = n_snv.groupby('vkey')['times_called'].sum()

    hs_set = {(str(g), int(pos)) for g, pos in hotspots()}
    major_drv_genes = set(unit_lr_df.index[unit_lr_df['prev'] >= 0.02].map(lambda u: u.split(':')[0]))

    M_all_snv = M[M.sid.isin(oral_all) & M.ref.isin(ACGT) & M.alt.isin(ACGT) & (M.nonsyn | (M.impact == 'Synonymous'))].copy()
    M_all_snv['vkey'] = M_all_snv['chr'].astype(str) + ':' + M_all_snv['pos'].astype(str) + ':' + M_all_snv['ref'] + '>' + M_all_snv['alt']
    M_all_snv['m_norm'] = M_all_snv['vkey'].map(norm_site_mol).fillna(0.0)
    M_all_snv['dx_loc'] = np.where(
        M_all_snv['impact'] == 'Promoter_hotspot',
        dx_map.get('TERT:promoter', DX_TOTAL_ORAL),
        M_all_snv['gene'].map(dx_map).fillna(DX_TOTAL_ORAL),
    )
    M_all_snv['p3000'] = 1.0 - np.exp(-3000.0 * (M_all_snv['m_norm'] / M_all_snv['dx_loc']))


    def classify_mrd_snv(row):
        if row['impact'] == 'Promoter_hotspot':
            return 'TERT promoter hotspot SNVs'
        if row['impact'] == 'Synonymous':
            return 'Synonymous coding SNVs'
        if pd.notna(row['codon']) and (str(row['gene']), int(row['codon'])) in hs_set:
            return 'Cancer-hotspot coding SNVs'
        if str(row['gene']) in major_drv_genes:
            return 'Non-hotspot driver-gene coding SNVs'
        return 'Other panel-gene coding SNVs'


    M_all_snv['mrd_class'] = M_all_snv.apply(classify_mrd_snv, axis=1)
    cls_order = [
        'TERT promoter hotspot SNVs',
        'Cancer-hotspot coding SNVs',
        'Non-hotspot driver-gene coding SNVs',
        'Other panel-gene coding SNVs',
        'Synonymous coding SNVs',
    ]
    mrd_cls_rows = []
    for cl_nm in cls_order:
        sub_c = M_all_snv[M_all_snv['mrd_class'] == cl_nm]
        mrd_cls_rows.append(dict(
            variant_class=cl_nm,
            n_tumour_SNV_calls=len(sub_c),
            n_unique_sites=int(sub_c['vkey'].nunique()),
            mean_coincidence_3000GE=float(sub_c['p3000'].mean()),
            frac_coincidence_gt5pct_3000GE=float((sub_c['p3000'] > 0.05).mean()),
            frac_coincidence_gt1pct_3000GE=float((sub_c['p3000'] > 0.01).mean()),
        ))
    mrd_cls_df = pd.DataFrame(mrd_cls_rows)
    mrd_cls_df.to_csv('results/mrd_variant_classes.tsv', sep='\t', index=False)
    print('\n--- MRD coincidence by variant class (3,000 GE) ---')
    print(mrd_cls_df.round(4).to_string(index=False))

    # Longitudinal post-operative saliva re-analysis in Cui et al. 2021 (T1 pre-op; T2 1m, T3 3m, T4 6m post-op) & Dal Secco 2024
    cui = pd.read_csv('data/ext_assays/cui2021/saliva_maf.tsv', sep='\t')
    cui['timepoint'] = cui['source'].str.extract(r'timepoint (T[1-4])')
    cui['in_tumour'] = cui['MAF_tumour'].notna() & (cui['MAF_tumour'].astype(str) != 'ND')
    cui['sal_vaf'] = pd.to_numeric(cui['MAF_saliva'], errors='coerce')
    cui_pos = cui[cui['sal_vaf'].notna()].copy()

    traj_rows = []
    for tp in ['T1', 'T2', 'T3', 'T4']:
        sub_tp = cui_pos[cui_pos['timepoint'] == tp]
        conc_tp = sub_tp[sub_tp['in_tumour']]
        disc_tp = sub_tp[~sub_tp['in_tumour']]
        pts_2conc = int((conc_tp.groupby('patient').size() >= 2).sum())
        pts_any_raw = int(sub_tp['patient'].nunique())
        pts_disc_only = int(len(set(disc_tp['patient']) - set(conc_tp['patient'])))
        traj_rows.append(dict(
            study='Cui 2021 longitudinal saliva cfDNA (n=11 OSCC; paired tumour WES)',
            timepoint=tp,
            total_saliva_calls=len(sub_tp),
            tumour_matched_calls=len(conc_tp),
            tumour_discordant_field_calls=len(disc_tp),
            discordant_call_fraction=len(disc_tp) / max(len(sub_tp), 1),
            patients_positive_unfiltered=pts_any_raw,
            patients_exclusively_discordant=pts_disc_only,
            patients_positive_2locus_tumour_matched=pts_2conc,
            discordant_examples='; '.join(f"{r.patient} {r.gene} ({r.sal_vaf:.2f}%)" for _, r in disc_tp.iterrows()),
        ))

    # Summarise longitudinal post-operative saliva calls in Dal Secco et al. 2024
    ds = pd.read_csv('data/ext_assays/dalsecco2024/saliva_maf.tsv', sep='\t')
    ds_h1_y220c = ds[(ds['patient'] == 'HNSCC_01') & (ds['mutation'].astype(str).str.contains('Tyr220Cys', na=False))]
    y220c_vafs = pd.to_numeric(ds_h1_y220c['MAF_saliva'], errors='coerce').dropna()
    ds_all_y220c = ds[ds['mutation'].astype(str).str.contains('Tyr220Cys', na=False)]
    n_y220c_samples = int(pd.to_numeric(ds_all_y220c['MAF_saliva'], errors='coerce').notna().sum())
    n_y220c_pts = int(ds_all_y220c['patient'].nunique())

    traj_rows.append(dict(
        study='Dal Secco 2024 tumour-agnostic saliva (HNSCC_01; primary tumour unsequenced, 4-yr relapse-free)',
        timepoint='T0-T6 (6/7 timepoints; 5/6 post-op)',
        total_saliva_calls=int(len(y220c_vafs)),
        tumour_matched_calls=np.nan,
        tumour_discordant_field_calls=np.nan,
        discordant_call_fraction=np.nan,
        patients_positive_unfiltered=1,
        patients_exclusively_discordant=np.nan,
        patients_positive_2locus_tumour_matched=np.nan,
        discordant_examples=(
            f'Persistent TP53 Y220C at {y220c_vafs.min():.3f}%-{y220c_vafs.max():.3f}% VAF across 6/7 timepoints '
            f'(recurrent across {n_y220c_samples} samples in {n_y220c_pts} patients)'
        ),
    ))

    traj_df = pd.DataFrame(traj_rows)
    traj_df.to_csv('results/longitudinal_mrd_trajectories.tsv', sep='\t', index=False)
    print('\n--- Longitudinal post-surgical saliva trajectories ---')
    print(traj_df[['study', 'timepoint', 'total_saliva_calls', 'tumour_matched_calls', 'tumour_discordant_field_calls', 'patients_positive_unfiltered', 'patients_exclusively_discordant', 'patients_positive_2locus_tumour_matched']].to_string(index=False))

    # ---------- Clinical subsites, smoking strata, and exposure-adaptive gating ----------
    tc = pd.read_csv('data/tcga_hnsc/clinical.tsv', sep='\t')
    tc_oral = tc[tc['sample'].isin(set(oralT))].set_index('sample')

    tierA_u = set(unit_lr_df.index[unit_lr_df.tier == 'Tier A'])
    taus_all = json.load(open('results/rinse_gates.json'))
    tau_msk5 = taus_all['30|0.0002|0.05']
    RG_std = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    L_base = unit_lambda(n, units=sorted(unit_lr_df.index), grid=GRID)
    mol_base = unit_molec(n, sorted(unit_lr_df.index))
    L_r30 = dilute(L_base, 30, grid=RG_std, mol=mol_base)
    sig_std = Signal(0.0065, 1.90)

    sub_strata = [
        ('TCGA Oral Tongue', sorted(tc_oral.index[tc_oral['subsite'] == 'Oral Tongue'])),
        ('TCGA Floor of Mouth', sorted(tc_oral.index[tc_oral['subsite'] == 'Floor of mouth'])),
        ('TCGA Buccal / Alveolar / Palate / Lip', sorted(tc_oral.index[tc_oral['subsite'].isin(['Buccal Mucosa', 'Alveolar Ridge', 'Hard Palate', 'Lip'])])),
        ('TCGA Oral Cavity NOS', sorted(tc_oral.index[tc_oral['subsite'] == 'Oral Cavity'])),
        ('TCGA Lifelong Never-Smokers', sorted(tc_oral.index[tc_oral['smoking_history'] == 1.0])),
        ('TCGA Ever-Smokers (current/reformed)', sorted(tc_oral.index[tc_oral['smoking_history'].isin([2.0, 3.0, 4.0, 5.0])])),
        ('TCGA Young Never-Smoking Tongue (<60 yr)', sorted(tc_oral.index[(tc_oral['subsite'] == 'Oral Tongue') & (tc_oral['smoking_history'] == 1.0) & (tc_oral['age'] < 60)])),
        ('MSK Primary OSCC', sorted(S[(S.cohort == 'MSK') & S.oral & (S.sample_type == 'Primary')].sid)),
        ('MSK Recurrent/Metastatic OSCC', sorted(S[(S.cohort == 'MSK') & S.oral & (S.sample_type != 'Primary')].sid)),
    ]

    subgroup_rows = []
    for s_lbl, s_ids in sub_strata:
        if not s_ids:
            continue
        TU_sub = list(tumour_units(M, s_ids))
        cov_ta = float(np.mean([len(set(us) & tierA_u) >= 1 for us in TU_sub]))
        cov_c7 = float(np.mean([any(u.split(':')[0] in {'TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'} for u in us) for us in TU_sub]))
        s_opt5, fp_opt5, _, _, yj_opt5 = evaluate(tau_msk5, L_r30, TU_sub, sig_std)
        subgroup_rows.append(dict(
            group_type='Clinical / Anatomical / Cohort Stratum',
            stratum=s_lbl,
            n_patients=len(s_ids),
            cov_TierA=cov_ta,
            cov_Core7=cov_c7,
            rinse_FP=fp_opt5,
            rinse_sens_opt5=s_opt5,
            rinse_youdenJ_opt5=yj_opt5,
        ))

    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_df.to_csv('results/clinical_subgroups.tsv', sep='\t', index=False)

    prev_df, _ = platform_unit_prevalence(M, S, sorted(unit_lr_df.index))
    cand_M = [u for u in sorted(unit_lr_df.index) if prev_df.loc[u, 'prev_MSK'] >= 0.02]
    TUm = list(tumour_units(M, oralM))
    TUt = list(tumour_units(M, oralT))
    adap_rows = []
    for exp_lbl, m_exp in [
        ('Young never-smoker (0.6x background; adaptive gate)', 0.6),
        ('Population baseline (1.0x background; adaptive gate)', 1.0),
        ('Older / moderate smoker (1.4x background; adaptive gate)', 1.4),
        ('Older heavy smoker (1.8x background; adaptive gate)', 1.8),
    ]:
        L_exp = L_r30 * m_exp
        tau_ad = optimise((L_exp + 0.5 / N_ORAL).loc[cand_M], TUm, sig_std, 0.0002, 0.05, grid=RG_std)
        s_m_ad, fp_ad, _, _, yj_m_ad = evaluate(tau_ad, L_exp, TUm, sig_std)
        s_t_ad, _, _, _, _ = evaluate(tau_ad, L_exp, TUt, sig_std)
        adap_rows.append(dict(
            exposure_profile=exp_lbl,
            background_multiplier=m_exp,
            n_MSK_patients=len(oralM),
            rinse_FP=fp_ad,
            rinse_MSK_sens=s_m_ad,
            rinse_MSK_youdenJ=yj_m_ad,
            rinse_TCGA_sens=s_t_ad,
            Naive_Core7_rinse_FP=1.0 - np.exp(-float((L_exp.loc[[u for u in L_exp.index if u.split(':')[0] in {'TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'}], 0.0002]).sum())),
        ))
    adap_df = pd.DataFrame(adap_rows)
    adap_df.to_csv('results/adaptive_rinse_gating.tsv', sep='\t', index=False)
    print('\n--- Clinical subsites and smoking strata ---')
    print(subgroup_df.round(4).to_string(index=False))
    print('\n--- Exposure-adaptive rinse gating ---')
    print(adap_df.round(4).to_string(index=False))

    # ---------- Gene-specific epidemiological exposure profiles (Yokoyama Table S11) ----------
    s11 = pd.read_excel('data/ext_assays/yokoyama2025/scitranslmed.adq6740_Suppl_Tables.xlsx', sheet_name='Table S11')
    gene_models = {'low': {}, 'high': {}}
    cur_risk = None
    cur_gene = None
    for idx, row in s11.iterrows():
        p_str = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ''
        d_str = str(row.iloc[2]).strip() if pd.notna(row.iloc[2]) else ''
        f_str = str(row.iloc[3]).strip() if pd.notna(row.iloc[3]) else ''
        v_str = str(row.iloc[4]).strip() if pd.notna(row.iloc[4]) else ''
        e_val = pd.to_numeric(row.iloc[5], errors='coerce')
        if p_str.startswith('Fig. 4B'):
            break
        if 'germline low-risk' in d_str and '_number ~' in f_str and ('age' in f_str):
            cur_risk = 'low'
            cur_gene = f_str.split('_number')[0].strip()
            gene_models[cur_risk][cur_gene] = {}
        elif 'germline high-risk' in d_str and '_number ~' in f_str and ('age' in f_str):
            cur_risk = 'high'
            cur_gene = f_str.split('_number')[0].strip()
            gene_models[cur_risk][cur_gene] = {}
        elif '_sumVAF ~' in f_str:
            cur_gene = None
        if cur_risk and cur_gene and pd.notna(e_val) and v_str in ('(Intercept)', 'age', 'alcohol', 'tobacco'):
            gene_models[cur_risk][cur_gene][v_str] = float(e_val)

    drv_low = gene_models['low'].pop('driver_mutation')
    drv_high = gene_models['high'].pop('driver_mutation')


    def eval_lin(coefs, age, alc, tob):
        return max(1e-6, coefs.get('(Intercept)', 0.0) + coefs.get('age', 0.0) * age + coefs.get('alcohol', 0.0) * alc + coefs.get('tobacco', 0.0) * tob)


    ref_age, ref_alc, ref_tob = 68.0, 3.0, 5.0
    ref_drv = eval_lin(drv_low, ref_age, ref_alc, ref_tob)

    profiles = [
        ('TwinsUK-like baseline (68y, 3 u/wk alcohol, 5 pack-yr, low-risk genotype)', 'low', 68.0, 3.0, 5.0),
        ('Heavy smoker, light drinker (68y, 3 u/wk, 40 pack-yr, low-risk genotype)', 'low', 68.0, 3.0, 40.0),
        ('Heavy drinker & smoker (70y, 30 u/wk, 40 pack-yr, ALDH2/ADH1B risk)', 'high', 70.0, 30.0, 40.0),
    ]

    tp53_u = [u for u in L_base.index if u.split(':')[0] == 'TP53']
    core7_u = [u for u in L_base.index if u.split(':')[0] in {'TP53', 'CDKN2A', 'PIK3CA', 'HRAS', 'NOTCH1', 'FAT1', 'CASP8'}]
    tierA_list = sorted(tierA_u)

    exp_prof_rows = []
    for prof_lbl, r_grp, p_age, p_alc, p_tob in profiles:
        overall_mult = eval_lin(drv_high if r_grp == 'high' else drv_low, p_age, p_alc, p_tob) / ref_drv
        g_mults = {}
        for g_nm in gene_models['low']:
            if g_nm == 'CDKN2A':
                g_mults[g_nm] = 1.0
            else:
                num = eval_lin(gene_models[r_grp][g_nm], p_age, p_alc, p_tob)
                den = eval_lin(gene_models['low'][g_nm], ref_age, ref_alc, ref_tob)
                g_mults[g_nm] = max(0.5, num / den)

        for unmodelled_mode, fb_mult in [('unmodelled=1.0x', 1.0), ('unmodelled=overall_driver_mult', overall_mult)]:
            if r_grp == 'low' and p_tob == 5.0 and unmodelled_mode != 'unmodelled=1.0x':
                continue
            u_scale = pd.Series({u: g_mults.get(u.split(':')[0], fb_mult) for u in L_base.index})
            L_swab_p = L_base.mul(u_scale, axis=0)
            L_rinse_p = L_r30.mul(u_scale, axis=0)
            fp_swab_tp53_05 = 1.0 - np.exp(-float(L_swab_p.loc[tp53_u, 0.005].sum()))
            fp_swab_c7_05 = 1.0 - np.exp(-float(L_swab_p.loc[core7_u, 0.005].sum()))
            fp_swab_c7_02 = 1.0 - np.exp(-float(L_swab_p.loc[core7_u, 0.002].sum()))
            fp_swab_ta_02 = 1.0 - np.exp(-float(L_swab_p.loc[tierA_list, 0.002].sum()))
            _, fp_rinse_fixed, _, _, _ = evaluate(tau_msk5, L_rinse_p, TUm, sig_std)
            tau_recal = optimise((L_rinse_p + 0.5 / N_ORAL).loc[cand_M], TUm, sig_std, 0.0002, 0.05, grid=RG_std)
            s_recal_M, fp_rinse_recal, _, _, j_recal_M = evaluate(tau_recal, L_rinse_p, TUm, sig_std)
            exp_prof_rows.append(dict(
                profile=prof_lbl,
                unmodelled_gene_assumption=unmodelled_mode,
                TP53_mult=round(g_mults['TP53'], 2),
                NOTCH1_mult=round(g_mults['NOTCH1'], 2),
                FAT1_mult=round(g_mults['FAT1'], 2),
                CDKN2A_mult=round(g_mults['CDKN2A'], 2),
                swab_FP_TP53_0p5pct=fp_swab_tp53_05,
                swab_FP_Core7_0p5pct=fp_swab_c7_05,
                swab_FP_Core7_0p2pct=fp_swab_c7_02,
                swab_FP_TierA_0p2pct=fp_swab_ta_02,
                rinse_FP_fixed_gates=fp_rinse_fixed,
                rinse_FP_recalibrated=fp_rinse_recal,
                rinse_MSK_sens_recalibrated=s_recal_M,
                rinse_MSK_youdenJ_recalibrated=j_recal_M,
            ))

    exp_prof_df = pd.DataFrame(exp_prof_rows)
    exp_prof_df.to_csv('results/gene_exposure_profiles.tsv', sep='\t', index=False)
    print('\n--- Gene-specific exposure profiles ---')
    print(exp_prof_df.round(4).to_string(index=False))

    # ---------- Clinical positive predictive Value (PPV) Across Pretest Prevalences ----------
    llr_sum_idx = pd.read_csv('results/bayesian_llr_summary.tsv', sep='\t').set_index('model')
    rinse_df = pd.read_csv('results/rinse_frontier.tsv', sep='\t')
    rinse_k30 = rinse_df[(rinse_df.k == 30) & (rinse_df.LoD == 0.0002) & (rinse_df.cohort == 'MSK')].set_index('panel')

    ppv_models = [
        ('Naive core-7 (0.02% LoD)', float(rinse_k30.loc['Naive core-7', 'FP']), float(rinse_k30.loc['Naive core-7', 'sens'])),
        ('Discrete VAF gating (FP <= 5%, MSK)', float(rinse_k30.loc['Optimised (FP<=0.05; trained MSK)', 'FP']), float(rinse_k30.loc['Optimised (FP<=0.05; trained MSK)', 'sens'])),
        ('Discrete VAF gating (FP <= 1%, MSK)', float(rinse_k30.loc['Optimised (FP<=0.01; trained MSK)', 'FP']), float(rinse_k30.loc['Optimised (FP<=0.01; trained MSK)', 'sens'])),
        ('Bayesian composite LLR (FP <= 5%, MSK)', float(llr_sum_idx.loc['Bayesian composite LLR (VAF + context; FP <= 5%, trained MSK)', 'FP']), float(llr_sum_idx.loc['Bayesian composite LLR (VAF + context; FP <= 5%, trained MSK)', 'sens_MSK'])),
        ('Bayesian composite LLR (FP <= 1%, MSK)', float(llr_sum_idx.loc['Bayesian composite LLR (VAF + context; FP <= 1%, trained MSK)', 'FP']), float(llr_sum_idx.loc['Bayesian composite LLR (VAF + context; FP <= 1%, trained MSK)', 'sens_MSK'])),
        ('Multimodal Bayesian LLR + lcWGS CNA (FP <= 5%)', float(llr_sum_idx.loc['Multimodal Bayesian LLR + paired lcWGS CNA (total FP <= 5%, trained MSK)', 'FP']), float(llr_sum_idx.loc['Multimodal Bayesian LLR + paired lcWGS CNA (total FP <= 5%, trained MSK)', 'sens_MSK'])),
    ]

    ppv_rows = []
    for m_lbl, fp_v, s_v in ppv_models:
        row_d = {'assay_strategy': m_lbl, 'healthy_FP': fp_v, 'MSK_sensitivity': s_v}
        for prev_lbl, pi in [('prev_0p1pct_general', 0.001), ('prev_1pct_high_risk', 0.01), ('prev_5pct_symptomatic_referral', 0.05)]:
            tp_rate = pi * s_v
            fp_rate = (1.0 - pi) * fp_v
            ppv = tp_rate / max(tp_rate + fp_rate, 1e-12)
            fp_per_tp = fp_rate / max(tp_rate, 1e-12)
            row_d[f'PPV_{prev_lbl}'] = ppv
            row_d[f'FP_per_TP_{prev_lbl}'] = round(fp_per_tp, 2)
        ppv_rows.append(row_d)

    ppv_df = pd.DataFrame(ppv_rows)
    ppv_df.to_csv('results/clinical_ppv.tsv', sep='\t', index=False)
    print('\n--- Clinical PPV across screening and triage prevalences ---')
    print(ppv_df.round(4).to_string(index=False))


if __name__ == '__main__':
    run_opmd_and_mrd_subgroups()
