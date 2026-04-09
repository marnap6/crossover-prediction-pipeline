import os
from collections import Counter
from itertools import product
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

import config

try:
    import pyranges as pr

    HAS_PYRANGES = True
except Exception:
    HAS_PYRANGES = False

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

# Konfiguracja silnika
MAX_MOTIFS = 100
USE_3MERS = True
USE_2MERS = True
KMER_K = 3
SKIP_SHAP = False


def parse_fasta_header(header):
    chrom, coords = header.split(":")
    start, end = map(int, coords.split("-"))
    return chrom, int(start), int(end)


def load_fasta_to_dataframe(fasta_file, label, max_records=None):
    rows = []
    for i, rec in enumerate(SeqIO.parse(fasta_file, "fasta")):
        if max_records and i >= max_records: break
        chrom, start, end = parse_fasta_header(rec.id)
        rows.append({'sequence': str(rec.seq).upper(), 'label': label, 'chrom': chrom, 'start': start, 'end': end})
    return pd.DataFrame(rows)


def fast_overlap_percent_methylation(regions_df, meth_bed):
    if not HAS_PYRANGES:
        meth = pd.read_csv(meth_bed, sep='\t', header=None,
                           names=['chrom', 'start', 'end', 'percent', 'state', 'color'])
        res = np.zeros(len(regions_df), dtype=float)
        for chrom, grp in regions_df.groupby('chrom'):
            if chrom not in meth['chrom'].values: continue
            meth_chr = meth[meth['chrom'] == chrom]
            for i, row in grp.iterrows():
                overlaps = meth_chr[(meth_chr['start'] <= row['end']) & (meth_chr['end'] >= row['start'])]
                if overlaps.empty:
                    res[i] = 0.0
                else:
                    total_weighted, total_overlap = 0.0, 0
                    for _, m in overlaps.iterrows():
                        ov_s, ov_e = max(row['start'], m['start']), min(row['end'], m['end'])
                        l = max(0, ov_e - ov_s)
                        total_weighted += m['percent'] * l
                        total_overlap += l
                    res[i] = (total_weighted / total_overlap) if total_overlap > 0 else 0.0
        return pd.Series(res, index=regions_df.index)
    else:
        regions_pr = pr.PyRanges(regions_df.rename(columns={'chrom': 'Chromosome', 'start': 'Start', 'end': 'End'}))
        meth_pr = pr.PyRanges(pd.read_csv(meth_bed, sep='\t', header=None,
                                          names=['Chromosome', 'Start', 'End', 'percent', 'state', 'color']))
        joined = regions_pr.join(meth_pr, suffix='_meth')
        if joined.df.empty: return pd.Series(0.0, index=regions_df.index)
        jdf = joined.df.copy()
        jdf['ov_start'] = jdf[['Start', 'Start_meth']].max(axis=1)
        jdf['ov_end'] = jdf[['End', 'End_meth']].min(axis=1)
        jdf['ov_len'] = (jdf['ov_end'] - jdf['ov_start']).clip(lower=0)
        jdf['weighted'] = jdf['percent'] * jdf['ov_len']
        agg = jdf.groupby(['Chromosome', 'Start', 'End']).agg({'weighted': 'sum', 'ov_len': 'sum'}).reset_index()
        agg['pct'] = agg['weighted'] / agg['ov_len'].replace({0: np.nan})
        regions_df = regions_df.copy()
        regions_df['_key'] = list(zip(regions_df['chrom'], regions_df['start'], regions_df['end']))
        agg['_key'] = list(zip(agg['Chromosome'], agg['Start'], agg['End']))
        pct_map = dict(zip(agg['_key'], agg['pct'].fillna(0.0)))
        return pd.Series(regions_df['_key'].map(lambda k: pct_map.get(k, 0.0)).values, index=regions_df.index)


def fast_min_distance_to_genes(regions_df, genes_bed):
    genes = pd.read_csv(genes_bed, sep='\t', header=None, names=['chrom', 'gene_start', 'gene_end'])
    if not HAS_PYRANGES:
        res = np.full(len(regions_df), np.inf)
        centers = (regions_df['start'] + regions_df['end']) / 2.0
        for chrom, grp in regions_df.groupby('chrom'):
            g = genes[genes['chrom'] == chrom]
            if g.empty: continue
            centers_chr = centers.loc[grp.index]
            for idx, center in centers_chr.items():
                starts, ends = g['gene_start'].values, g['gene_end'].values
                inside = (center >= starts) & (center <= ends)
                if inside.any():
                    res[idx] = 0.0
                else:
                    res[idx] = np.minimum(np.abs(starts - center), np.abs(ends - center)).min()
        maxf = np.nanmax(res[np.isfinite(res)]) if np.isfinite(res).any() else 1e6
        res[~np.isfinite(res)] = maxf + 1000
        return pd.Series(res, index=regions_df.index)
    else:
        regions_pr = pr.PyRanges(regions_df.rename(columns={'chrom': 'Chromosome', 'start': 'Start', 'end': 'End'}))
        genes_pr = pr.PyRanges(genes.rename(columns={'chrom': 'Chromosome', 'gene_start': 'Start', 'gene_end': 'End'}))
        nearest = regions_pr.nearest(genes_pr)
        if nearest.df.empty: return pd.Series(np.full(len(regions_df), 1e6), index=regions_df.index)
        dist_series = pd.Series(nearest.df['Distance'].values, index=regions_df.index)
        return dist_series.fillna(dist_series.max() + 1000)


def load_vcf_snps(vcf_file):
    rows = []
    with open(vcf_file) as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split('\t')
            gt = (parts[9] if len(parts) > 9 else "0/0").split(':')[0]
            rows.append({'chrom': parts[0], 'pos': int(parts[1]),
                         'is_het': int(('0' in gt and '1' in gt) or ('1' in gt and '0' in gt))})
    return pd.DataFrame(rows)


def fast_snp_features(regions_df, snp_df):
    if snp_df.empty:
        return pd.DataFrame({'snp_count': 0, 'het_count': 0, 'snp_density': 0.0, 'het_rate': 0.0},
                            index=regions_df.index)
    if HAS_PYRANGES:
        regs_pr = pr.PyRanges(regions_df.rename(columns={'chrom': 'Chromosome', 'start': 'Start', 'end': 'End'}))
        snp_df2 = snp_df.rename(columns={'chrom': 'Chromosome', 'pos': 'Start'})
        snp_df2['End'] = snp_df2['Start'] + 1
        joined = regs_pr.join(pr.PyRanges(snp_df2[['Chromosome', 'Start', 'End', 'is_het']]))
        if joined.df.empty: return pd.DataFrame({'snp_count': 0, 'het_count': 0, 'snp_density': 0.0, 'het_rate': 0.0},
                                                index=regions_df.index)
        j = joined.df.copy()
        j['region_key'] = list(zip(j['Chromosome'], j['Start'], j['End']))
        counts = j.groupby('region_key').agg({'Start_b': 'count', 'is_het': 'sum'}).reset_index()
        key_to_counts = dict(zip(counts['region_key'], zip(counts['Start_b'], counts['is_het'])))
        keys = list(zip(regions_df['chrom'], regions_df['start'], regions_df['end']))
        lengths = (regions_df['end'] - regions_df['start']).values
        sc = np.array([key_to_counts.get(k, (0, 0))[0] for k in keys])
        hc = np.array([key_to_counts.get(k, (0, 0))[1] for k in keys])
        return pd.DataFrame({'snp_count': sc, 'het_count': hc, 'snp_density': sc / lengths, 'het_rate': hc / lengths},
                            index=regions_df.index)
    else:
        res = {'snp_count': [], 'het_count': [], 'snp_density': [], 'het_rate': []}
        for _, row in regions_df.iterrows():
            dfc = snp_df[snp_df['chrom'] == row['chrom']]
            sel = dfc[(dfc['pos'] >= row['start']) & (dfc['pos'] <= row['end'])]
            sc, hc, L = len(sel), sel['is_het'].sum(), max(1, row['end'] - row['start'])
            res['snp_count'].append(sc);
            res['het_count'].append(hc);
            res['snp_density'].append(sc / L);
            res['het_rate'].append(hc / L)
        return pd.DataFrame(res, index=regions_df.index)


def load_gff_te(gff_file):
    rows = []
    with open(gff_file) as f:
        for line in f:
            if line.startswith('#'): continue
            p = line.strip().split('\t')
            if len(p) > 8 and (p[1] == "RepeatMasker" or 'repeat' in p[1].lower()):
                rows.append({'chrom': p[0], 'start': int(p[3]), 'end': int(p[4])})
    return pd.DataFrame(rows)


def fast_te_features(regions_df, te_df):
    if te_df.empty: return pd.DataFrame({'te_bases': 0, 'te_density': 0.0}, index=regions_df.index)
    if HAS_PYRANGES:
        regs_pr = pr.PyRanges(regions_df.rename(columns={'chrom': 'Chromosome', 'start': 'Start', 'end': 'End'}))
        te_pr = pr.PyRanges(te_df.rename(columns={'chrom': 'Chromosome', 'start': 'Start', 'end': 'End'}))
        joined = regs_pr.join(te_pr)
        if joined.df.empty: return pd.DataFrame({'te_bases': 0, 'te_density': 0.0}, index=regions_df.index)
        j = joined.df.copy()
        j['ov_len'] = (j[['End', 'End_b']].min(axis=1) - j[['Start', 'Start_b']].max(axis=1)).clip(lower=0)
        j['region_key'] = list(zip(j['Chromosome'], j['Start'], j['End']))
        key_to_ov = dict(zip(j.groupby('region_key')['ov_len'].sum().reset_index()['region_key'],
                             j.groupby('region_key')['ov_len'].sum().reset_index()['ov_len']))
        tb = np.array(
            [key_to_ov.get(k, 0) for k in list(zip(regions_df['chrom'], regions_df['start'], regions_df['end']))])
        return pd.DataFrame({'te_bases': tb, 'te_density': tb / (regions_df['end'] - regions_df['start']).values},
                            index=regions_df.index)
    else:
        tb, td = [], []
        for _, row in regions_df.iterrows():
            overlaps = te_df[
                (te_df['chrom'] == row['chrom']) & (te_df['start'] <= row['end']) & (te_df['end'] >= row['start'])]
            ov = sum(
                max(0, min(row['end'], t['end']) - max(row['start'], t['start']) + 1) for _, t in overlaps.iterrows())
            tb.append(ov);
            td.append(ov / max(1, row['end'] - row['start']))
        return pd.DataFrame({'te_bases': tb, 'te_density': td}, index=regions_df.index)


def compute_sequence_features(sequence, kmers_list=None, motifs=None, use_2mers=True, use_3mers=False):
    seq = sequence.upper()
    feats = {
        'gc_content': (seq.count('G') + seq.count('C')) / len(seq) if len(seq) else 0.0,
        'gc_skew': (seq.count('G') - seq.count('C')) / (seq.count('G') + seq.count('C')) if seq.count('G') + seq.count(
            'C') else 0.0,
        'at_skew': (seq.count('A') - seq.count('T')) / (seq.count('A') + seq.count('T')) if seq.count('A') + seq.count(
            'T') else 0.0,
        'lz77_compression': len(__import__('zlib').compress(seq.encode())) / len(seq) if len(seq) else 0.0
    }
    if kmers_list:
        c = Counter(seq[i:i + len(kmers_list[0])] for i in range(len(seq) - len(kmers_list[0]) + 1))
        for kmer in kmers_list: feats[f"kmer_{kmer}"] = c.get(kmer, 0)

    def avg_dist(km):
        pos = [];
        st = 0
        while (idx := seq.find(km, st)) != -1: pos.append(idx); st = idx + 1
        return float(np.mean(np.diff(pos))) if len(pos) >= 2 else 0.0

    if use_2mers:
        for p in product("ATGC", repeat=2): feats[f"{''.join(p)}_avg_distance"] = avg_dist(''.join(p))
    if use_3mers and not motifs:
        for p in product("ATGC", repeat=3): feats[f"{''.join(p)}_avg_distance"] = avg_dist(''.join(p))

    if motifs:
        for m in motifs:
            pos = [];
            st = 0
            while (idx := seq.find(m, st)) != -1: pos.append(idx); st = idx + 1
            feats[f"{m}_count"] = len(pos)
            feats[f"{m}_avgdist"] = float(np.mean(np.diff(pos))) if len(pos) >= 2 else 0.0
    return feats


def main():
    print("Loading FASTA files...")
    df_rec = load_fasta_to_dataframe(config.RECOMBINED_FASTA, 1, max_records=config.MAX_RECORDS)
    df_bg = load_fasta_to_dataframe(config.BACKGROUND_FASTA, 0, max_records=config.MAX_RECORDS)
    df = pd.concat([df_rec, df_bg], ignore_index=True)

    print("Computing percent methylation (fast)...")
    df['percent_methylation'] = fast_overlap_percent_methylation(df[['chrom', 'start', 'end']], config.METHYL_BED)
    print("Computing min distance to genes (fast)...")
    df['min_gene_distance'] = fast_min_distance_to_genes(df[['chrom', 'start', 'end']], config.GENES_BED)

    print("Loading VCF (SNPs) and computing SNP features...")
    snp_feats = fast_snp_features(df[['chrom', 'start', 'end']], load_vcf_snps(config.VCF_FILE))
    df = pd.concat([df.reset_index(drop=True), snp_feats.reset_index(drop=True)], axis=1)

    print("Loading GFF TE and computing TE overlap...")
    te_feats = fast_te_features(df[['chrom', 'start', 'end']], load_gff_te(config.GFF_TE))
    df = pd.concat([df.reset_index(drop=True), te_feats.reset_index(drop=True)], axis=1)

    bases = ['A', 'C', 'G', 'T']
    tri = [''.join(p) for p in product(bases, repeat=3)]
    canon = {}
    for m in [m * 3 for m in tri] + [m * 4 for m in tri]:
        L = len(m)
        all_rots = [m[i:] + m[:i] for i in range(L)] + [
            m.translate(str.maketrans("ACGT", "TGCA"))[::-1][i:] + m.translate(str.maketrans("ACGT", "TGCA"))[::-1][:i]
            for i in range(L)]
        canon.setdefault(min(all_rots), []).append(m)
    periodic_keys = sorted(canon.keys())[:MAX_MOTIFS]

    sample_seqs = df['sequence'].sample(n=min(500, len(df)), random_state=config.RANDOM_STATE).tolist()
    cnt = Counter()
    for s in sample_seqs: cnt.update(s.upper()[i:i + KMER_K] for i in range(len(s.upper()) - KMER_K + 1))
    kmers_list = [kmer for kmer, _ in cnt.most_common(64)]

    print("Computing sequence-level features in parallel...")
    results = Parallel(n_jobs=config.N_JOBS, backend="loky")(
        delayed(compute_sequence_features)(seq, kmers_list, periodic_keys, USE_2MERS, USE_3MERS) for seq in
        df['sequence'].tolist()
    )
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(results).fillna(0.0).reset_index(drop=True)], axis=1)

    numeric_feats = [f"kmer_{km}" for km in kmers_list] + \
                    ['gc_content', 'gc_skew', 'at_skew', 'lz77_compression', 'percent_methylation', 'min_gene_distance',
                     'snp_count', 'het_count', 'snp_density', 'het_rate', 'te_bases', 'te_density'] + \
                    [c for c in df.columns if
                     any(c.endswith(s) for s in ['_count', '_avgdist']) and c.startswith(tuple(periodic_keys))] + \
                    [c for c in df.columns if c.endswith('_avg_distance') and len(c.split('_')[0]) == 2]
    numeric_feats = [f for f in numeric_feats if f in df.columns]

    scaler = StandardScaler()
    X = df[numeric_feats].fillna(0.0)
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=config.RANDOM_STATE,
                                                        stratify=y)
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, class_weight='balanced',
                                n_jobs=config.N_JOBS, random_state=config.RANDOM_STATE)

    print("Training RandomForest...")
    rf.fit(X_train, y_train)

    print("Saving model and metadata...")
    dump(rf, config.MODEL_PATH)
    dump(scaler, config.SCALER_PATH)
    with open(config.FEATURES_PATH, "w") as fh:
        json.dump(numeric_feats, fh)
    print("DONE.")


if __name__ == "__main__":
    main()