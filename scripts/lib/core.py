"""Core somatic marker-unit classification and Cancer Hotspots v2 lookup."""
import os
import struct
import numpy as np
import pandas as pd

TRUNC = ['Nonsense', 'Frameshift', 'Essential_Splice']

# Tumour-suppressor genes with loss-of-function truncating variants included in reportable units
TSG = [
    'TP53', 'CDKN2A', 'FAT1', 'NOTCH1', 'CASP8', 'AJUBA', 'KMT2D', 'NSD1', 'ARID1A', 'PTEN', 'RB1', 'FBXW7',
    'EP300', 'CREBBP', 'ZNF750', 'TGFBR2', 'SMAD4', 'NOTCH2', 'NOTCH3', 'KDM6A', 'ARID2', 'KMT2C', 'ASXL1',
    'TET2', 'DNMT3A', 'CHEK2', 'ATM', 'PPM1D', 'NF1', 'RASA1', 'EPHA2', 'FAT2', 'FAT4', 'ZFP36L2', 'MGA',
    'BCORL1', 'KDM5C', 'RBM10', 'CIC', 'ARID1B', 'SETD2', 'STAG2', 'PIK3R1', 'B2M',
    'KEAP1', 'CUL3', 'BAP1', 'PBRM1', 'APC', 'ATRX', 'BRCA1', 'BRCA2', 'CDH1', 'NF2',
    'RNF43', 'SMARCA4', 'ZFHX3', 'FUBP1', 'NCOR1', 'LATS1', 'LATS2', 'PTCH1', 'TSC1', 'TSC2', 'ATR', 'USP9X',
    'BCOR', 'KMT2B', 'KMT2A', 'CTCF', 'GATA3', 'RUNX1', 'WT1', 'CBL', 'SH2B3', 'EZH2', 'STK11',
    'VHL', 'MEN1', 'DICER1',
]


def load_normal():
    norm_df = pd.read_pickle('work/normal_annot.pkl')
    norm_df['k'] = (norm_df.bam_mut - norm_df.times_called).clip(lower=0)
    norm_df['nn'] = norm_df.bam_cov - norm_df.duplex_cov
    norm_df['uv'] = norm_df.k / norm_df.nn
    return norm_df


def _parse_xls_hotspots(path):
    """Extract (Hugo_Symbol, Amino_Acid_Position) pairs from the first worksheet of a legacy .xls workbook."""
    with open(path, 'rb') as fh:
        data = fh.read()
    sec_size = 1 << struct.unpack_from('<H', data, 30)[0]
    dir_sec = struct.unpack_from('<I', data, 48)[0]
    difat = [s for s in struct.unpack_from('<109I', data, 76) if s < 0xFFFFFFFC]
    fat = []
    for s in difat:
        fat.extend(struct.unpack_from(f'<{sec_size // 4}I', data, (s + 1) * sec_size))

    def read_chain(start):
        out = bytearray()
        cur = start
        while cur < 0xFFFFFFFC:
            out.extend(data[(cur + 1) * sec_size : (cur + 2) * sec_size])
            cur = fat[cur]
        return bytes(out)

    dir_bytes = read_chain(dir_sec)
    wb_stream = None
    for offset in range(0, len(dir_bytes), 128):
        nlen = struct.unpack_from('<H', dir_bytes, offset + 64)[0]
        name = dir_bytes[offset : offset + nlen - 2].decode('utf-16le', errors='ignore')
        if name in ('Workbook', 'Book'):
            st0, sz = struct.unpack_from('<II', dir_bytes, offset + 116)
            wb_stream = read_chain(st0)[:sz]
            break
    if wb_stream is None:
        raise RuntimeError(f'Workbook stream not found in {path}')

    pos = 0
    sst = []
    sheet_idx = -1
    cells = {}
    while pos < len(wb_stream):
        rec_type, rec_len = struct.unpack_from('<HH', wb_stream, pos)
        pos += 4
        chunks = [wb_stream[pos : pos + rec_len]]
        pos += rec_len
        while pos < len(wb_stream) and struct.unpack_from('<H', wb_stream, pos)[0] == 0x3C:
            _, cont_len = struct.unpack_from('<HH', wb_stream, pos)
            pos += 4
            chunks.append(wb_stream[pos : pos + cont_len])
            pos += cont_len
        if rec_type == 0xFC:
            _, n_uniq = struct.unpack_from('<II', chunks[0], 0)
            ptr = [0, 8]

            def read_bytes(n_bytes):
                buf = bytearray()
                while n_bytes > 0:
                    avail = len(chunks[ptr[0]]) - ptr[1]
                    take = min(n_bytes, avail)
                    buf.extend(chunks[ptr[0]][ptr[1] : ptr[1] + take])
                    ptr[1] += take
                    n_bytes -= take
                    if n_bytes > 0:
                        ptr[0] += 1
                        ptr[1] = 0
                return bytes(buf)

            for _ in range(n_uniq):
                if ptr[1] >= len(chunks[ptr[0]]):
                    ptr[0] += 1
                    ptr[1] = 0
                slen = struct.unpack_from('<H', read_bytes(2))[0]
                flags = read_bytes(1)[0]
                rt_runs = struct.unpack_from('<H', read_bytes(2))[0] if (flags & 0x08) else 0
                ext_sz = struct.unpack_from('<I', read_bytes(4))[0] if (flags & 0x04) else 0
                chars = []
                rem = slen
                is16 = bool(flags & 0x01)
                while rem > 0:
                    if ptr[1] >= len(chunks[ptr[0]]):
                        ptr[0] += 1
                        is16 = bool(chunks[ptr[0]][0] & 0x01)
                        ptr[1] = 1
                    avail_chars = (len(chunks[ptr[0]]) - ptr[1]) // (2 if is16 else 1)
                    take = min(rem, avail_chars)
                    raw = chunks[ptr[0]][ptr[1] : ptr[1] + take * (2 if is16 else 1)]
                    ptr[1] += len(raw)
                    rem -= take
                    chars.append(raw.decode('utf-16le' if is16 else 'latin1'))
                if rt_runs:
                    read_bytes(4 * rt_runs)
                if ext_sz:
                    read_bytes(ext_sz)
                sst.append(''.join(chars))
        elif rec_type == 0x809:
            if struct.unpack_from('<H', chunks[0], 2)[0] == 0x10:
                sheet_idx += 1
        elif sheet_idx == 0:
            blk = chunks[0]
            if rec_type == 0xFD:
                r_i, c_i, _, s_i = struct.unpack_from('<HHHI', blk, 0)
                cells[(r_i, c_i)] = sst[s_i]
            elif rec_type == 0x203:
                r_i, c_i, _, val = struct.unpack_from('<HHHd', blk, 0)
                cells[(r_i, c_i)] = val
            elif rec_type == 0x27E:
                r_i, c_i, _, rk = struct.unpack_from('<HHHI', blk, 0)
                val = (rk >> 2) if (rk & 2) else struct.unpack('<d', struct.pack('<II', 0, rk & ~3))[0]
                if rk & 1:
                    val /= 100.0
                cells[(r_i, c_i)] = val

    max_row = max(r_i for r_i, _ in cells)
    pairs = set()
    for r_i in range(1, max_row + 1):
        gene = cells.get((r_i, 0))
        aa_pos = cells.get((r_i, 1))
        if gene and aa_pos is not None:
            try:
                pairs.add((str(gene), int(float(aa_pos))))
            except ValueError:
                pass
    return pairs


_HOTSPOTS_CACHE = None
_FULL_GENES_CACHE = None


def hotspots():
    global _HOTSPOTS_CACHE
    if _HOTSPOTS_CACHE is None:
        xlsx_path = 'data/hotspots/hotspots_v2.xlsx'
        xls_path = 'data/hotspots/hotspots_v2.xls'
        if os.path.exists(xlsx_path):
            hs_df = pd.read_excel(xlsx_path, sheet_name='SNV-hotspots')
            hs_df = hs_df[pd.to_numeric(hs_df.Amino_Acid_Position, errors='coerce').notna()]
            _HOTSPOTS_CACHE = set(zip(hs_df.Hugo_Symbol, hs_df.Amino_Acid_Position.astype(int)))
        elif os.path.exists(xls_path):
            _HOTSPOTS_CACHE = _parse_xls_hotspots(xls_path)
        else:
            raise FileNotFoundError('Expected data/hotspots/hotspots_v2.xls or data/hotspots/hotspots_v2.xlsx')
    return _HOTSPOTS_CACHE


def full_genes():
    """Panel genes with full coding coverage in Lawson et al. 2025 (excludes 36 hotspot-only baited targets)."""
    global _FULL_GENES_CACHE
    if _FULL_GENES_CACHE is None:
        if os.path.exists('work/panel_genes.tsv'):
            pg = pd.read_csv('work/panel_genes.tsv', sep='\t', dtype=str)
            genes = pg.loc[pg.target_type != 'Hotspot', 'gene'].replace(
                {'CDKN2A.p16INK4a': 'CDKN2A', 'CDKN2A.p14arf': 'CDKN2A_ARF'}
            )
            _FULL_GENES_CACHE = set(genes.dropna())
        else:
            _FULL_GENES_CACHE = set(TSG) - {'CDH1', 'EZH2', 'DICER1'}
    return _FULL_GENES_CACHE


def classify(df, gcol='gene'):
    """Assign marker unit and clinical reportability flags to annotated somatic variant rows."""
    hs_set = hotspots()
    fg_set = full_genes()
    genes = df[gcol]
    imp = df.impact
    codon = pd.to_numeric(df.codon, errors='coerce')
    is_trunc = imp.isin(TRUNC)
    is_tsg = genes.isin(TSG) & genes.isin(fg_set)
    is_hs = np.array([(g_nm, int(c_pos)) in hs_set if pd.notna(c_pos) else False for g_nm, c_pos in zip(genes, codon)])
    unit = pd.Series(index=df.index, dtype=object)
    unit[is_trunc & is_tsg] = genes[is_trunc & is_tsg] + ':trunc'
    is_mis = imp.isin(['Missense', 'Inframe_indel'])
    unit[is_mis & (genes == 'TP53')] = 'TP53:mis'
    unit[is_mis & (genes == 'CDKN2A')] = 'CDKN2A:mis'
    unit[is_mis & is_hs & ~genes.isin(['TP53', 'CDKN2A'])] = genes[is_mis & is_hs & ~genes.isin(['TP53', 'CDKN2A'])] + ':hotspot'
    unit[imp == 'Promoter_hotspot'] = 'TERT:promoter'
    out = df.copy()
    out['unit'] = unit
    out['reportable'] = unit.notna()
    out['nonsyn'] = ~imp.isin(['Synonymous', 'noncoding', 'refmismatch', 'other'])
    return out

