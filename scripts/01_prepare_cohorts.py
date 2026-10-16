# Cohort ingestion, Ensembl GRCh37 transcript lookup, uniform codon/TERT re-annotation, and unit classification
import argparse
import json
import os
import sys
import time

sys.path.insert(0, 'scripts/lib')
import numpy as np
import pandas as pd
import requests
from annot import Annot, load_tcga_mc3
from core import classify, load_normal

MSK_STUDIES = ['msk_impact_50k_2026', 'msk_met_2021', 'msk_impact_2017', 'hnc_mskcc_2016']
TERT_HOTSPOTS = {
    ('5', 1295228): 'C228T',
    ('5', 1295250): 'C250T',
    ('5', 1295242): 'CC242TT',
    ('5', 1295243): 'CC243TT',
}
TERT_POS = {pos: lbl for (_, pos), lbl in TERT_HOTSPOTS.items()}
ORAL_CAVITY_SITES = {
    'Oral Tongue', 'Floor of mouth', 'Buccal Mucosa', 'Alveolar Ridge', 'Hard Palate', 'Lip', 'Oral Cavity',
}


def load_normal_tables():
    os.makedirs('work', exist_ok=True)
    muts_df = pd.read_excel('data/lawson/sp/MOESM10.xlsx', dtype={'chr': str})
    muts_df.to_pickle('work/normal_muts.pkl')
    print('Normal oral mutation table:', muts_df.shape)
    panel_df = pd.read_excel('data/lawson/sp/MOESM3.xlsx', sheet_name=0, dtype=str)
    panel_df.to_csv('work/panel_genes.tsv', sep='\t', index=False)


def fetch_ensembl_transcripts():
    session = requests.Session()
    base_url = 'https://grch37.rest.ensembl.org'

    def fetch_json(endpoint):
        for _ in range(6):
            try:
                resp = session.get(base_url + endpoint, headers={'Content-Type': 'application/json'}, timeout=60)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    time.sleep(float(resp.headers.get('Retry-After', 2)))
                elif resp.status_code == 400:
                    return None
                else:
                    time.sleep(2)
            except requests.RequestException:
                time.sleep(3)
        return None

    genes_df = pd.read_csv('work/panel_genes.tsv', sep='\t', dtype=str)
    tx_cache = {}
    if os.path.exists('data/lawson/tx.json'):
        with open('data/lawson/tx.json', encoding='utf-8') as fh:
            tx_cache = json.load(fh)

    for _, row in genes_df.iterrows():
        if row.gene in tx_cache:
            continue
        prot = fetch_json(f'/lookup/id/{row.protein_id}')
        if not prot:
            continue
        tx = fetch_json(f"/lookup/id/{prot['Parent']}?expand=1")
        if not tx:
            continue
        exons = sorted((e['start'], e['end']) for e in tx['Exon'])
        cds_start, cds_end = tx['Translation']['start'], tx['Translation']['end']
        cds = [(max(s, cds_start), min(e, cds_end)) for s, e in exons if e >= cds_start and s <= cds_end]
        seqs = []
        for s, e in cds:
            reg = fetch_json(f"/sequence/region/human/{tx['seq_region_name']}:{s - 3}..{e + 3}:1")
            seqs.append(reg['seq'])
        tx_cache[row.gene] = dict(
            chr=tx['seq_region_name'],
            strand=tx['strand'],
            tx=tx['id'],
            cds=cds,
            seqs=seqs,
            exons=exons,
        )
        os.makedirs('data/lawson', exist_ok=True)
        with open('data/lawson/tx.json', 'w', encoding='utf-8') as fh:
            json.dump(tx_cache, fh)
    print('Cached transcripts:', len(tx_cache))


def fetch_tcga_clinical():
    if os.path.exists('data/tcga_hnsc/clinical.tsv'):
        return
    base_url = 'https://www.cbioportal.org/api'
    headers = {'Accept': 'application/json'}
    os.makedirs('data/tcga_hnsc', exist_ok=True)
    tables = []
    for data_type in ('SAMPLE', 'PATIENT'):
        url = f'{base_url}/studies/hnsc_tcga/clinical-data?clinicalDataType={data_type}&projection=SUMMARY&pageSize=1000000'
        resp = requests.get(url, headers=headers, timeout=300)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json())
        id_col = 'sampleId' if data_type == 'SAMPLE' else 'patientId'
        wide = df.pivot_table(index=id_col, columns='clinicalAttributeId', values='value', aggfunc='first')
        if data_type == 'SAMPLE':
            wide['patientId'] = df.drop_duplicates('sampleId').set_index('sampleId').patientId
        tables.append(wide)
    joined = tables[0].join(tables[1], on='patientId', rsuffix='_pt').reset_index()
    subsite = joined.get('PRIMARY_SITE_PATIENT', pd.Series('', index=joined.index)).astype(str)
    p16 = joined.get('HPV_STATUS_P16', pd.Series(np.nan, index=joined.index)).astype(str).str.lower()
    ish = joined.get('HPV_STATUS_ISH', pd.Series(np.nan, index=joined.index)).astype(str).str.lower()
    hpv_clin = pd.Series(None, index=joined.index, dtype=object)
    hpv_clin[(p16 == 'negative') | (ish == 'negative')] = 'negative'
    hpv_clin[(p16 == 'positive') | (ish == 'positive')] = 'positive'
    out = pd.DataFrame({
        'sample': joined['sampleId'].astype(str),
        'patient': joined['patientId'].astype(str),
        'subsite': subsite,
        'oral_cavity': subsite.isin(ORAL_CAVITY_SITES).astype(int),
        'hpv_clinical': hpv_clin,
        'age': pd.to_numeric(joined.get('AGE', pd.Series(np.nan, index=joined.index)), errors='coerce'),
        'smoking_history': pd.to_numeric(joined.get('TOBACCO_SMOKING_HISTORY_INDICATOR', pd.Series(np.nan, index=joined.index)), errors='coerce'),
        'clinical_stage': joined.get('CLINICAL_STAGE', pd.Series(np.nan, index=joined.index)),
        'pathologic_stage': joined.get('AJCC_PATHOLOGIC_TUMOR_STAGE', pd.Series(np.nan, index=joined.index)),
        'cT': joined.get('CLIN_T_STAGE', pd.Series(np.nan, index=joined.index)),
        'pT': joined.get('AJCC_TUMOR_PATHOLOGIC_PT', pd.Series(np.nan, index=joined.index)),
    })
    out = out[out['sample'].str.endswith('-01')].drop_duplicates('patient')
    out.to_csv('data/tcga_hnsc/clinical.tsv', sep='\t', index=False)


def fetch_cbioportal_cohorts():
    base_url = 'https://www.cbioportal.org/api'
    headers = {'Content-Type': 'application/json', 'Accept': 'application/json'}
    hnscc_pattern = 'Oral Cavity|Head and Neck Squamous|Larynx Squamous|Hypopharynx Squamous|Oropharynx Squamous'
    keep_cols = [
        'study', 'sampleId', 'patientId', 'gene.hugoGeneSymbol', 'chr',
        'startPosition', 'endPosition', 'referenceAllele', 'variantAllele',
        'proteinChange', 'mutationType', 'tumorAltCount', 'tumorRefCount',
    ]
    os.makedirs('data/cbio', exist_ok=True)
    all_muts = []
    for study in MSK_STUDIES:
        tables = []
        for data_type in ('SAMPLE', 'PATIENT'):
            url = f'{base_url}/studies/{study}/clinical-data?clinicalDataType={data_type}&projection=SUMMARY&pageSize=10000000'
            resp = requests.get(url, headers=headers, timeout=600)
            resp.raise_for_status()
            df = pd.DataFrame(resp.json())
            id_col = 'sampleId' if data_type == 'SAMPLE' else 'patientId'
            wide = df.pivot_table(index=id_col, columns='clinicalAttributeId', values='value', aggfunc='first')
            if data_type == 'SAMPLE':
                wide['patientId'] = df.drop_duplicates('sampleId').set_index('sampleId').patientId
            tables.append(wide)
        clin_df = tables[0].join(tables[1], on='patientId', rsuffix='_pt')
        clin_df.to_csv(f'data/cbio/{study}_clin.tsv', sep='\t')

        hn_samples = clin_df[clin_df.CANCER_TYPE_DETAILED.astype(str).str.contains(hnscc_pattern)]
        sample_ids = list(hn_samples.index)
        m_resp = requests.post(
            f'{base_url}/molecular-profiles/{study}_mutations/mutations/fetch?projection=DETAILED',
            headers=headers,
            data=json.dumps({'sampleIds': sample_ids}),
            timeout=900,
        )
        m_resp.raise_for_status()
        mut_df = pd.json_normalize(m_resp.json())
        mut_df['study'] = study
        all_muts.append(mut_df[[col for col in keep_cols if col in mut_df]])
        hn_samples.assign(study=study).to_csv(f'data/cbio/{study}_hn_samples.tsv', sep='\t')
        print(study, len(sample_ids), mut_df.shape)
    pd.concat(all_muts, ignore_index=True).to_csv('data/cbio/hn_mutations.tsv', sep='\t', index=False)


def annotate_and_classify():
    annotator = Annot()

    norm_df = pd.read_pickle('work/normal_muts.pkl')
    records = []
    for ch, pos, ref, mut, var_type in zip(norm_df.chr, norm_df.pos, norm_df.ref, norm_df.mut, norm_df.type):
        if var_type == 'snv':
            records.append(annotator.snv(ch, pos, ref, mut))
        elif var_type in ('del', 'ins'):
            records.append(annotator.indel(ch, pos, ref, mut))
        else:
            records.append(annotator.mnv(ch, pos, ref, mut))
    norm_df[['gene', 'impact', 'aa', 'codon']] = pd.DataFrame(records, index=norm_df.index)
    norm_df['gene'] = norm_df.gene.replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
    is_tert = np.array([
        (c, p) in TERT_HOTSPOTS and r[:1] == 'G' and m[:1] == 'A'
        for c, p, r, m in zip(norm_df.chr, norm_df.pos, norm_df.ref, norm_df.mut)
    ])
    norm_df.loc[is_tert, 'gene'] = 'TERT'
    norm_df.loc[is_tert, 'impact'] = 'Promoter_hotspot'
    norm_df.loc[is_tert, 'aa'] = [TERT_HOTSPOTS[(c, p)] for c, p in zip(norm_df.chr[is_tert], norm_df.pos[is_tert])]
    norm_df.to_pickle('work/normal_annot.pkl')

    def annotate_table(df, chr_col, pos_col, ref_col, alt_col):
        out = []
        for ch, pos, ref, alt in zip(df[chr_col].astype(str).str.replace('chr', ''), df[pos_col], df[ref_col], df[alt_col]):
            ref = '' if (ref in ('-', None) or pd.isna(ref)) else ref
            alt = '' if (alt in ('-', None) or pd.isna(alt)) else alt
            pos = int(pos)
            if ch == '5' and pos in TERT_POS and ref[:1] == 'G' and alt[:1] == 'A':
                out.append(('TERT', 'Promoter_hotspot', TERT_POS[pos], None))
                continue
            if len(ref) == 1 and len(alt) == 1:
                out.append(annotator.snv(ch, pos, ref, alt))
            elif len(ref) == len(alt) and len(ref) > 1:
                out.append(annotator.mnv(ch, pos, ref, alt))
            elif len(ref) > len(alt):
                out.append(annotator.indel(ch, pos - 1, 'N' + ref, 'N' + alt))
            else:
                out.append(annotator.indel(ch, pos, 'N' + ref, 'N' + alt))
        df = df.copy()
        df[['pgene', 'impact', 'aa', 'codon']] = pd.DataFrame(out, index=df.index)
        df['pgene'] = df.pgene.replace({'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'})
        return df

    clin_tcga = pd.read_csv('data/tcga_hnsc/clinical.tsv', sep='\t', low_memory=False)
    mc3 = load_tcga_mc3(set(clin_tcga['sample']))
    clin_tcga = clin_tcga[clin_tcga['sample'].isin(mc3['sample'].unique())]
    tcga_ann = annotate_table(mc3, 'chr', 'start', 'reference', 'alt')
    tcga_ann = tcga_ann[tcga_ann.pgene.notna()].rename(columns={'sample': 'sid', 'DNA_VAF': 'vaf'})
    tcga_ann['cohort'] = 'TCGA'
    tcga_ann['pid'] = tcga_ann.sid.str[:12]

    sample_tables = [
        pd.DataFrame({
            'sid': clin_tcga['sample'],
            'pid': clin_tcga.patient,
            'cohort': 'TCGA',
            'oral': clin_tcga.oral_cavity == 1,
            'subsite': clin_tcga.subsite,
            'hpv': clin_tcga.hpv_clinical if 'hpv_clinical' in clin_tcga else np.nan,
            'age': clin_tcga.age,
            'smoking': clin_tcga.smoking_history,
            'exome': True,
        })
    ]
    mut_tables = [
        tcga_ann[['cohort', 'sid', 'pid', 'pgene', 'impact', 'aa', 'codon', 'vaf', 'chr', 'start', 'reference', 'alt']].rename(
            columns={'start': 'pos', 'reference': 'ref'}
        )
    ]

    cbio = pd.read_csv('data/cbio/hn_mutations.tsv', sep='\t', dtype={'chr': str})
    cbio = cbio[cbio.study.isin(MSK_STUDIES)].copy()
    cbio = annotate_table(cbio, 'chr', 'startPosition', 'referenceAllele', 'variantAllele')
    cbio = cbio[cbio.pgene.notna()]
    cbio['vaf'] = cbio.tumorAltCount / (cbio.tumorAltCount + cbio.tumorRefCount)

    sm = pd.concat(
        [
            pd.read_csv(f'data/cbio/{s}_hn_samples.tsv', sep='\t', index_col=0, low_memory=False).assign(study=s)
            for s in sorted(cbio.study.unique())
        ]
    ).copy()
    sm['sid'] = sm.index
    sm['pidu'] = sm.patientId.astype(str)
    sm['oral'] = sm.CANCER_TYPE_DETAILED.astype(str).str.contains('Oral')
    sm['not_oral'] = (~sm['oral']).astype(int)
    sm['not_prim'] = (sm['SAMPLE_TYPE'].astype(str) != 'Primary').astype(int)
    priority_map = {'msk_impact_50k_2026': 0, 'msk_met_2021': 1, 'msk_impact_2017': 2, 'hnc_mskcc_2016': 3}
    sm['pr'] = sm.study.map(priority_map).fillna(9)
    sm = sm.sort_values(['not_oral', 'not_prim', 'pr']).drop_duplicates('pidu')
    sm['cohort'] = 'MSK'

    cbio = cbio[cbio.sampleId.isin(sm.sid)].merge(
        sm[['sid', 'pidu', 'cohort', 'study']].rename(columns={'study': 'st2'}),
        left_on=['sampleId', 'study'],
        right_on=['sid', 'st2'],
    )
    mut_tables.append(
        cbio.rename(columns={'pidu': 'pid', 'startPosition': 'pos', 'referenceAllele': 'ref', 'variantAllele': 'alt'})[
            ['cohort', 'sid', 'pid', 'pgene', 'impact', 'aa', 'codon', 'vaf', 'chr', 'pos', 'ref', 'alt']
        ]
    )
    sample_tables.append(
        pd.DataFrame({
            'sid': sm.sid,
            'pid': sm.pidu,
            'cohort': sm.cohort,
            'oral': sm.oral,
            'subsite': sm.CANCER_TYPE_DETAILED,
            'panel': sm.get('GENE_PANEL'),
            'sample_type': sm.get('SAMPLE_TYPE'),
            'exome': False,
        })
    )

    M = pd.concat(mut_tables, ignore_index=True)
    S = pd.concat(sample_tables, ignore_index=True)
    S['sid'] = S.sid.astype(str)
    S['pid'] = S.pid.astype(str)
    M['sid'] = M.sid.astype(str)
    M['pid'] = M.pid.astype(str)
    S['age'] = pd.to_numeric(S.age, errors='coerce')
    M['pos'] = pd.to_numeric(M.pos)
    M['codon'] = pd.to_numeric(M.codon)
    for col in ('subsite', 'hpv', 'smoking', 'panel', 'sample_type'):
        S[col] = S[col].astype(str)

    M.to_pickle('work/cancer_muts.pkl')
    S.to_pickle('work/cancer_samples.pkl')

    norm_cls = classify(load_normal())
    norm_cls.to_pickle('work/normal_cls.pkl')
    tum_cls = classify(M.rename(columns={'pgene': 'gene'}))
    tum_cls.to_pickle('work/cancer_cls.pkl')
    print('Normal nonsyn:', int(norm_cls.nonsyn.sum()), 'reportable:', int(norm_cls.reportable.sum()))
    print('Tumour nonsyn:', int(tum_cls.nonsyn.sum()), 'reportable:', int(tum_cls.reportable.sum()))


def main():
    parser = argparse.ArgumentParser(description='Prepare normal and OSCC cohorts onto uniform GRCh37 transcripts')
    parser.add_argument('--download', action='store_true', help='Fetch Ensembl GRCh37 transcripts, TCGA clinical metadata, and MSK cBioPortal cohorts')
    args = parser.parse_args()

    if not os.path.exists('work/panel_genes.tsv') or not os.path.exists('work/normal_muts.pkl'):
        load_normal_tables()
    if args.download:
        fetch_ensembl_transcripts()
        fetch_tcga_clinical()
        fetch_cbioportal_cohorts()
    elif not os.path.exists('data/lawson/tx.json'):
        fetch_ensembl_transcripts()
    annotate_and_classify()


if __name__ == '__main__':
    main()
