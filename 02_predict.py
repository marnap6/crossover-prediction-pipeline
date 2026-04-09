import os
import json
import numpy as np
import pandas as pd
from collections import Counter
from joblib import Parallel, delayed, load
from Bio import SeqIO
import config


def normalize_chrom(series): return series.astype(str).str.replace('chr', '', regex=False)


def parse_header(header):
    try:
        c, coords = header.split(":")
        s, e = map(int, coords.split("-"))
        return c.replace('chr', ''), int(s), int(e)
    except:
        return "Unknown", 0, 0


def load_bed(path, ftype='bed'):
    if not os.path.exists(path): return pd.DataFrame()
    df = pd.read_csv(path, sep='\t', comment='#', header=None)
    df[0] = normalize_chrom(df[0])
    if ftype == 'gff': return df.iloc[:, [0, 3, 4]].rename(columns={0: 'chrom', 3: 'start', 4: 'end'})
    cols = {0: 'chrom', 1: 'start', 2: 'end'}
    return df.rename(columns=cols)[list(cols.values())]


def fast_dist(r_df, p_df):
    if p_df.empty: return pd.Series(1e6, index=r_df.index)
    chrom = r_df['chrom'].iloc[0]
    pts = p_df[p_df['chrom'] == chrom]
    if pts.empty: return pd.Series(1e6, index=r_df.index)
    res = np.full(len(r_df), 1e6)
    ps, pe = pts['start'].values, pts['end'].values
    inds, cvals = r_df.index.values, (r_df['start'].values + r_df['end'].values) / 2.0
    for i in range(len(inds)):
        c = cvals[i]
        if ((c >= ps) & (c <= pe)).any():
            res[inds[i]] = 0.0
        else:
            res[inds[i]] = np.min(np.minimum(np.abs(ps - c), np.abs(pe - c)))
    return pd.Series(res, index=r_df.index)


def fast_overlap(r_df, i_df):
    if i_df.empty: return pd.Series(0.0, index=r_df.index)
    chrom = r_df['chrom'].iloc[0]
    ich = i_df[i_df['chrom'] == chrom]
    if ich.empty: return pd.Series(0.0, index=r_df.index)
    res = np.zeros(len(r_df))
    ist, ien = ich['start'].values, ich['end'].values
    inds, wst, wen = r_df.index.values, r_df['start'].values, r_df['end'].values
    for i in range(len(inds)):
        idx_s, idx_e = np.searchsorted(ien, wst[i], side='right'), np.searchsorted(ist, wen[i], side='left')
        if idx_s >= idx_e: continue
        os_arr, oe_arr = np.maximum(ist[idx_s:idx_e], wst[i]), np.minimum(ien[idx_s:idx_e], wen[i])
        res[inds[i]] = np.sum(np.maximum(0, oe_arr - os_arr))
    return pd.Series(res, index=r_df.index)


def process_seq(df, kmers, motifs):
    seqs = df['sequence'].tolist()

    def w(s):
        s = s.upper();
        L = len(s) if len(s) > 0 else 1
        g, c, a, t = s.count('G'), s.count('C'), s.count('A'), s.count('T')
        lz = len(__import__('zlib').compress(s.encode())) / L
        res = [(g + c) / L, ((g - c) / (g + c) if g + c > 0 else 0), ((a - t) / (a + t) if a + t > 0 else 0), lz]
        ck = Counter(s[i:i + 3] for i in range(len(s) - 2))
        res += [ck.get(k, 0) for k in kmers]
        for m in motifs:
            st, pos = 0, []
            while (idx := s.find(m, st)) != -1: pos.append(idx); st = idx + 1
            res += [len(pos), float(np.mean(np.diff(pos))) if len(pos) > 1 else 0.0]
        return res

    r = Parallel(n_jobs=config.N_JOBS)(delayed(w)(s) for s in seqs)
    cols = ['gc_content', 'gc_skew', 'at_skew', 'lz77'] + [f'kmer_{k}' for k in kmers]
    for m in motifs: cols += [f'{m}_count', f'{m}_avgdist']
    return pd.DataFrame(r, columns=cols, index=df.index)


def main():
    print("=== GENOME PREDICTOR (FAST PIPELINE) ===")
    if not os.path.exists(config.MODEL_PATH):
        print(f"BŁĄD: Nie znaleziono modelu: {config.MODEL_PATH}")
        return

    model = load(config.MODEL_PATH)
    scaler = load(config.SCALER_PATH)
    with open(config.FEATURES_PATH) as f:
        features = json.load(f)

    kmers = [c.split('_')[1] for c in features if c.startswith('kmer_')]
    motifs = [c.split('_')[0] for c in features if c.endswith('_count')]

    genes = load_bed(config.GENES_BED)
    te = load_bed(config.GFF_TE, 'gff')
    fasta_files = [f for f in os.listdir(config.INPUT_FASTA_DIR) if f.endswith((".fasta", ".fa"))]

    for f_name in fasta_files:
        print(f"\n--- Przetwarzanie: {f_name} ---")
        rows = []
        for rec in SeqIO.parse(os.path.join(config.INPUT_FASTA_DIR, f_name), "fasta"):
            c, s, e = parse_header(rec.id)
            rows.append({'chrom': c, 'start': s, 'end': e, 'sequence': str(rec.seq).upper()})
        if not rows: continue

        df = pd.DataFrame(rows)
        df['min_gene_distance'] = fast_dist(df, genes)
        df['gene_overlap_bases'] = fast_overlap(df, genes)
        df['te_bases'] = fast_overlap(df, te)
        df['te_density'] = df['te_bases'] / (df['end'] - df['start']).replace(0, 1)

        X_full = pd.concat([df, process_seq(df, kmers, motifs)], axis=1).fillna(0.0)
        for m in [c for c in features if c not in X_full.columns]: X_full[m] = 0.0

        out_df = df[['chrom', 'start', 'end']].copy()
        out_df['recomb_prob'] = model.predict_proba(scaler.transform(X_full[features]))[:, 1]
        out_df.to_csv(os.path.join(config.PREDICTIONS_DIR, f_name.replace(".fasta", "_predictions.tsv")), sep='\t',
                      index=False)
        print("   -> Zapisano.")


if __name__ == "__main__":
    main()