"""GRCh37 transcript codon, indel, and multi-nucleotide variant annotation and TCGA MC3 ingestion."""
import json
import os
import numpy as np
import pandas as pd

_BASES = 'TCAG'
_AA_SEQ = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
CODON = {
    b1 + b2 + b3: _AA_SEQ[idx]
    for idx, (b1, b2, b3) in enumerate((x, y, z) for x in _BASES for y in _BASES for z in _BASES)
}

COMP = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N'}
IMPACT_RANK = {
    'Nonsense': 0,
    'Essential_Splice': 1,
    'Frameshift': 1,
    'Missense': 2,
    'Start_loss': 2,
    'Stop_loss': 2,
    'Synonymous': 3,
    'refmismatch': 4,
    'other': 4,
    'noncoding': 5,
}


class Annot:
    def __init__(self, path='data/lawson/tx.json'):
        with open(path, encoding='utf-8') as fh:
            self.tx = json.load(fh)
        self.pos2 = {}
        self.splice = {}
        self.cdsseq = {}
        self.gene_iv = {}
        for gene, tx_info in sorted(self.tx.items(), key=lambda kv: kv[0] != 'CDKN2A.p14arf'):
            cds = tx_info['cds']
            strand = tx_info['strand']
            chrom = tx_info['chr']
            base_by_pos = {}
            for (seg_start, _), seg_seq in zip(cds, tx_info['seqs']):
                for offset, nt in enumerate(seg_seq):
                    base_by_pos[seg_start - 3 + offset] = nt
            pos_list = []
            for seg_start, seg_end in cds:
                pos_list.extend(range(seg_start, seg_end + 1))
            if strand == -1:
                pos_list = pos_list[::-1]
            cds_str = ''.join(base_by_pos[p] for p in pos_list)
            if strand == -1:
                cds_str = ''.join(COMP[nt] for nt in cds_str)
            self.cdsseq[gene] = cds_str
            for idx, p in enumerate(pos_list):
                self.pos2[(chrom, p)] = (gene, idx)
            for exon_idx, (seg_start, seg_end) in enumerate(cds):
                if exon_idx > 0:
                    for p in (seg_start - 2, seg_start - 1):
                        self.splice[(chrom, p)] = gene
                if exon_idx < len(cds) - 1:
                    for p in (seg_end + 1, seg_end + 2):
                        self.splice[(chrom, p)] = gene
            self.gene_iv[gene] = (chrom, cds[0][0], cds[-1][1], strand)

    def snv(self, ch, pos, ref, alt):
        key = (ch, pos)
        if key in self.pos2:
            gene, idx = self.pos2[key]
            strand = self.tx[gene]['strand']
            cds_str = self.cdsseq[gene]
            r_nt, a_nt = (ref, alt) if strand == 1 else (COMP.get(ref, 'N'), COMP.get(alt, 'N'))
            if cds_str[idx] != r_nt:
                return (gene, 'refmismatch', None, None)
            c0 = idx - idx % 3
            ref_cod = cds_str[c0 : c0 + 3]
            if len(ref_cod) < 3:
                return (gene, 'other', None, None)
            alt_cod = ref_cod[: idx % 3] + a_nt + ref_cod[idx % 3 + 1 :]
            ref_aa, alt_aa = CODON.get(ref_cod, 'X'), CODON.get(alt_cod, 'X')
            codon_num = c0 // 3 + 1
            if ref_aa == alt_aa:
                imp = 'Synonymous'
            elif alt_aa == '*':
                imp = 'Nonsense'
            elif ref_aa == '*':
                imp = 'Stop_loss'
            elif codon_num == 1:
                imp = 'Start_loss'
            else:
                imp = 'Missense'
            return (gene, imp, f'{ref_aa}{codon_num}{alt_aa}', codon_num)
        if key in self.splice:
            return (self.splice[key], 'Essential_Splice', None, None)
        return (None, 'noncoding', None, None)

    def mnv(self, ch, pos, ref, alt):
        """Annotate DNV/MNV jointly across affected codons when all changed bases fall inside one coding sequence."""
        if len(ref) != len(alt):
            return (None, 'other', None, None)
        diffs = [(pos + j, r_nt, a_nt) for j, (r_nt, a_nt) in enumerate(zip(ref, alt)) if r_nt != a_nt]
        if not diffs:
            return (None, 'noncoding', None, None)
        coding_hits = [(self.pos2[(ch, p)], p, r_nt, a_nt) for p, r_nt, a_nt in diffs if (ch, p) in self.pos2]
        if len(coding_hits) == len(diffs) and len({h[0][0] for h in coding_hits}) == 1:
            gene = coding_hits[0][0][0]
            strand = self.tx[gene]['strand']
            cds_str = self.cdsseq[gene]
            cds_mut = list(cds_str)
            for (_, idx), _, r_nt, a_nt in coding_hits:
                rb = r_nt if strand == 1 else COMP.get(r_nt, 'N')
                ab = a_nt if strand == 1 else COMP.get(a_nt, 'N')
                if cds_str[idx] != rb:
                    return (gene, 'refmismatch', None, None)
                cds_mut[idx] = ab
            c0s = sorted({idx - idx % 3 for (_, idx), *_ in coding_hits})
            codon_res = []
            for c0 in c0s:
                ref_cod = cds_str[c0 : c0 + 3]
                alt_cod = ''.join(cds_mut[c0 : c0 + 3])
                if len(ref_cod) < 3:
                    codon_res.append((gene, 'other', None, None))
                    continue
                ref_aa, alt_aa = CODON.get(ref_cod, 'X'), CODON.get(alt_cod, 'X')
                codon_num = c0 // 3 + 1
                if ref_aa == alt_aa:
                    imp = 'Synonymous'
                elif alt_aa == '*':
                    imp = 'Nonsense'
                elif ref_aa == '*':
                    imp = 'Stop_loss'
                elif codon_num == 1:
                    imp = 'Start_loss'
                else:
                    imp = 'Missense'
                codon_res.append((gene, imp, f'{ref_aa}{codon_num}{alt_aa}', codon_num))
            codon_res.sort(key=lambda item: IMPACT_RANK[item[1]])
            best = codon_res[0]
            aa_lbl = best[2] if len(c0s) == 1 else 'MNV'
            return (gene, best[1], aa_lbl, best[3])
        per_base = [self.snv(ch, p, r_nt, a_nt) for p, r_nt, a_nt in diffs]
        per_base.sort(key=lambda item: IMPACT_RANK[item[1]])
        best = per_base[0]
        return (best[0], best[1], 'MNV', best[3])

    def indel(self, ch, pos, ref, alt):
        """Classify VCF-anchored insertions and deletions across coding exons and +-2 bp splice sites."""
        delta_len = len(alt) - len(ref)
        span = range(pos + 1, pos + len(ref)) if len(ref) > len(alt) else range(pos, pos + 2)
        hit = [self.pos2[(ch, p)] for p in span if (ch, p) in self.pos2]
        sp = [self.splice[(ch, p)] for p in span if (ch, p) in self.splice]
        if hit:
            gene = hit[0][0]
            codon_num = min(h[1] for h in hit) // 3 + 1
            return (gene, 'Inframe_indel' if delta_len % 3 == 0 else 'Frameshift', None, codon_num)
        if sp:
            return (sp[0], 'Essential_Splice', None, None)
        return (None, 'noncoding', None, None)


def load_tcga_mc3(sample_set=None):
    """Load TCGA-HNSC MC3 somatic calls from UCSC Xena HNSC_mc3.txt.gz or NCI GDC mc3.v0.2.8.PUBLIC.maf.gz."""
    xena_path = 'data/tcga_hnsc/HNSC_mc3.txt.gz'
    if os.path.exists(xena_path):
        df = pd.read_csv(xena_path, sep='\t', dtype={'chr': str}, low_memory=False)
        if sample_set is not None:
            df = df[df['sample'].isin(sample_set)].copy()
        return df
    gdc_path = 'data/tcga_hnsc/mc3.v0.2.8.PUBLIC.maf.gz'
    if not os.path.exists(gdc_path):
        raise FileNotFoundError(
            'Expected data/tcga_hnsc/mc3.v0.2.8.PUBLIC.maf.gz (NCI GDC) or data/tcga_hnsc/HNSC_mc3.txt.gz'
        )
    use_cols = [
        'Tumor_Sample_Barcode', 'Chromosome', 'Start_Position', 'End_Position',
        'Reference_Allele', 'Tumor_Seq_Allele2', 'Hugo_Symbol',
        'Variant_Classification', 'HGVSp_Short', 't_alt_count', 't_depth', 'FILTER',
    ]
    chunks = []
    for chunk in pd.read_csv(gdc_path, sep='\t', comment='#', usecols=lambda c: c in use_cols, chunksize=200000, low_memory=False):
        if 'FILTER' in chunk.columns:
            chunk = chunk[chunk['FILTER'].isna() | (chunk['FILTER'] == 'PASS')]
        chunk['sample'] = chunk['Tumor_Sample_Barcode'].astype(str).str[:15]
        if sample_set is not None:
            chunk = chunk[chunk['sample'].isin(sample_set)]
        if len(chunk):
            chunks.append(chunk)
    raw = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=use_cols + ['sample'])
    t_alt = pd.to_numeric(raw.get('t_alt_count'), errors='coerce')
    t_dep = pd.to_numeric(raw.get('t_depth'), errors='coerce')
    return pd.DataFrame({
        'sample': raw['sample'],
        'chr': raw['Chromosome'].astype(str).str.replace('^chr', '', regex=True),
        'start': pd.to_numeric(raw['Start_Position'], errors='coerce'),
        'end': pd.to_numeric(raw['End_Position'], errors='coerce'),
        'reference': raw['Reference_Allele'],
        'alt': raw['Tumor_Seq_Allele2'],
        'gene': raw['Hugo_Symbol'],
        'effect': raw['Variant_Classification'],
        'Amino_Acid_Change': raw.get('HGVSp_Short', pd.Series(dtype=object)),
        'DNA_VAF': t_alt / t_dep.replace(0, np.nan),
    })
