# Oral leukoplakia and Fanconi anaemia brush concordance and paired somatic CNA validation
import sys
sys.path.insert(0, 'scripts/lib')
import numpy as np
import pandas as pd
from scipy import stats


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


if __name__ == '__main__':
    run_opmd_and_mrd_subgroups()
