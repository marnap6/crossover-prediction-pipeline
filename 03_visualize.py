import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import numpy as np
from scipy.interpolate import make_interp_spline
from sklearn.preprocessing import minmax_scale
import config

CENTROMERES = {
    "A01": (13429467, 19461730), "A02": (18014870, 18395614), "A03": (31291529, 37706983),
    "A04": (6225738, 7697430), "A05": (12268671, 29192680), "A06": (12724469, 32881125),
    "A07": (3355288, 8176400), "A08": (4482485, 12820813), "A09": (19540071, 32490614),
    "A10": (3407210, 9585822), "C01": (28093399, 29398725), "C02": (43273523, 43841688),
    "C03": (47337016, 49832447), "C04": (22413162, 28374342), "C05": (21487494, 27923789),
    "C06": (13283684, 15872456), "C07": (11413954, 15549438), "C08": (7105951, 9813269),
    "C09": (30854070, 33634728)
}


def create_directories(base_path, combinations):
    for combo in combinations:
        path = os.path.join(base_path, combo)
        for sub in ["prediction", "probability", "prediction_vs_real_line", "bar_plots"]:
            os.makedirs(os.path.join(path, sub), exist_ok=True)


def load_crossovers(chrom_lengths):
    if not os.path.exists(config.REAL_CROSSOVERS_BED):
        print(f"Brak pliku {config.REAL_CROSSOVERS_BED} - pomijam dane rzeczywiste.")
        return {}, pd.DataFrame(columns=["chrom", "start", "end", "id"])
    crossovers = pd.read_csv(config.REAL_CROSSOVERS_BED, sep="\t", header=None, names=["chrom", "start", "end", "id"])
    crossover_bins = {}
    for chrom, length in chrom_lengths.items():
        bins = list(range(0, length + config.BIN_SIZE, config.BIN_SIZE)) or [0, length]
        bin_intervals = pd.IntervalIndex.from_breaks(bins, closed="left")
        bin_counts = pd.Series(0, index=bin_intervals)
        for _, row in crossovers[crossovers["chrom"] == chrom].iterrows():
            try:
                if (idx := bin_intervals.get_indexer([row["start"]])[0]) != -1: bin_counts.iloc[idx] += 1
            except:
                pass
        crossover_bins[chrom] = bin_counts
    return crossover_bins, crossovers


def group_predictions(df, max_gap):
    pred_df = df[df["prediction_custom"] == 1].copy().sort_values("start").reset_index(drop=True)
    if pred_df.empty: return 0
    group_ids = [0];
    group_id = 0
    for i in range(1, len(pred_df)):
        if pred_df.loc[i, "start"] - pred_df.loc[i - 1, "end"] <= max_gap:
            group_ids.append(group_id)
        else:
            group_id += 1; group_ids.append(group_id)
    pred_df["group"] = group_ids
    return pred_df["group"].nunique()


def generate_chrom_plots(df, chrom, crossover_bins, chrom_length, output_path, apply_scaling):
    bins = range(0, chrom_length + config.BIN_SIZE, config.BIN_SIZE)
    if len(bins) < 2: return

    # Wykres 1
    if not (pred_df := df[df["prediction_custom"] == 1]).empty:
        plt.figure(figsize=(12, 4))
        pred_counts, _ = np.histogram(pred_df["mid"], bins=bins)
        plt.bar([bins[i] + config.BIN_SIZE / 2 for i in range(len(pred_counts))], pred_counts,
                width=config.BIN_SIZE * 0.9, color="steelblue", edgecolor="black")
        if chrom in CENTROMERES: plt.axvspan(CENTROMERES[chrom][0], CENTROMERES[chrom][1], color="gray", alpha=0.3,
                                             label="Centromer")
        plt.title(f"Predykcje crossing-overów: {chrom}");
        plt.xlim(0, chrom_length);
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, "prediction", f"{chrom}.png"));
        plt.close()

    # Wykres 2
    plt.figure(figsize=(12, 4))
    prob_sum = df.groupby(pd.cut(df["mid"], bins=bins))["recomb_prob"].sum()
    plt.plot([i.mid for i in prob_sum.index], prob_sum.values, linestyle="-", color="darkgreen")
    if chrom in CENTROMERES: plt.axvspan(CENTROMERES[chrom][0], CENTROMERES[chrom][1], color="gray", alpha=0.3,
                                         label="Centromer")
    plt.title(f"Suma prawdopodobieństw rekombinacji: {chrom}");
    plt.xlim(0, chrom_length);
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "probability", f"{chrom}.png"));
    plt.close()

    # Wykres 3
    if chrom in crossover_bins:
        real_vals, pred_vals = np.array(crossover_bins[chrom].values, dtype=float), np.array(
            df.groupby(pd.cut(df["mid"], bins=bins))["prediction_custom"].sum().values, dtype=float)
        bin_centers = np.array([i.mid for i in crossover_bins[chrom].index])
        if apply_scaling:
            if len(real_vals) > 0 and real_vals.max() > 0: real_vals = minmax_scale(real_vals)
            if len(pred_vals) > 0 and pred_vals.max() > 0: pred_vals = minmax_scale(pred_vals)
        if len(bin_centers) > 3:
            xnew = np.linspace(bin_centers.min(), bin_centers.max(), 500)
            real_y, pred_y = np.maximum(make_interp_spline(bin_centers, real_vals, k=3)(xnew), 0), np.maximum(
                make_interp_spline(bin_centers, pred_vals, k=3)(xnew), 0)
        else:
            xnew, real_y, pred_y = bin_centers, real_vals, pred_vals
        plt.figure(figsize=(12, 4))
        plt.plot(xnew, real_y, label="Rzeczywiste CO", color="orange");
        plt.plot(xnew, pred_y, label="Predykcje CO", color="steelblue")
        if chrom in CENTROMERES: plt.axvspan(CENTROMERES[chrom][0], CENTROMERES[chrom][1], color="gray", alpha=0.3,
                                             label="Centromer")
        plt.title(f"Porównanie CO: {chrom}");
        plt.xlim(0, chrom_length);
        plt.legend();
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, "prediction_vs_real_line", f"{chrom}.png"));
        plt.close()


def generate_bar_plots(real_co_norm, pred_co_norm, output_path, title_suffix):
    common_chroms = sorted(set(real_co_norm.index) & set(pred_co_norm.index))
    if not common_chroms: return
    plt.figure(figsize=(14, 6))
    plt.bar([i - 0.2 for i in range(len(common_chroms))], real_co_norm.loc[common_chroms], width=0.4,
            label="Rzeczywiste CO/Mb", color="orange")
    plt.bar([i + 0.2 for i in range(len(common_chroms))], pred_co_norm.loc[common_chroms], width=0.4,
            label="Predykcje CO/Mb", color="steelblue")
    plt.xticks(range(len(common_chroms)), common_chroms, rotation=45);
    plt.title(f"Porównanie CO na Mb: {title_suffix}");
    plt.legend();
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "bar_plots", f"porownanie_co_{title_suffix}.png"));
    plt.close()


def main():
    files = glob.glob(os.path.join(config.PREDICTIONS_DIR, "*_predictions.tsv"))
    if not files: return print(f"BŁĄD: Nie znaleziono plików tsv w folderze {config.PREDICTIONS_DIR}")

    chrom_lengths, all_data = {}, {}
    for file in files:
        df = pd.read_csv(file, sep="\t")
        if "model_prob" in df.columns: df = df.rename(columns={"model_prob": "recomb_prob"})
        chrom = df["chrom"].iloc[0]
        chrom_lengths[chrom], all_data[chrom] = df["end"].max(), df

    crossover_bins, crossovers = load_crossovers(chrom_lengths)
    combinations = [f"threshold_{t}/{g}/{s}" for t in config.THRESHOLDS for g in ["no_grouping", "with_grouping"] for s
                    in ["no_scaling", "with_scaling"]]
    create_directories(config.PLOTS_DIR, combinations)

    for combo in combinations:
        parts = combo.split("/")
        threshold, grouping, scaling = float(parts[0].split("_")[1]), "with_grouping" in parts[1], "with_scaling" in \
                                       parts[2]
        output_path = os.path.join(config.PLOTS_DIR, combo)
        print(f"Processing: {combo}")

        predicted_counts = {}
        for chrom, df in all_data.items():
            df = df.copy()
            df["prediction_custom"] = (df["recomb_prob"] >= threshold).astype(int)
            df["mid"] = (df["start"] + df["end"]) // 2
            generate_chrom_plots(df, chrom, crossover_bins, chrom_lengths[chrom], output_path, scaling)
            predicted_counts[chrom] = group_predictions(df, config.MAX_GAP) if grouping else df[
                "prediction_custom"].sum()

        real_co_counts = crossovers["chrom"].value_counts()
        for ch in chrom_lengths:
            if ch not in real_co_counts: real_co_counts[ch] = 0

        generate_bar_plots(
            (real_co_counts / pd.Series(chrom_lengths)) * 1_000_000,
            (pd.Series(predicted_counts) / pd.Series(chrom_lengths)) * 1_000_000,
            output_path, f"thr{threshold}_grp{grouping}_scl{scaling}"
        )


if __name__ == "__main__":
    main()