"""ขั้นที่ 5: ปรับพารามิเตอร์ K-Means

A) scaler (standard / minmax / robust) x k (2-6)
     -> results/ecg_tuning_scaler_k.csv
     -> results/ecg_tuning_best.csv, ecg_tuning_crosstab_best.csv (ชุดที่ ARI สูงสุด)
B) init (k-means++ / random) x n_init (1 / 10 / 20) x 10 seeds (k=5, StandardScaler)
     -> results/ecg_tuning_stability.csv (ทุก seed), ecg_tuning_params.csv (สรุป)

max_iter (300) และ algorithm (lloyd) ตรึงไว้ ไม่ได้ทดสอบ
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score, normalized_mutual_info_score, silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from evaluation import make_crosstab, purity
from load_data import (
    CLASS_NAMES, FEATURE_COLS, RESULTS_DIR, SEED, ensure_dirs, load_features,
    sample_index,
)

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
K_RANGE = range(2, 7)
INITS = ["k-means++", "random"]
N_INITS = [1, 10, 20]
N_SEEDS = 10


def tune_scaler_k(df):
    y = df["label"].to_numpy()
    F = df[FEATURE_COLS]
    idx = sample_index(len(df))

    rows, best = [], None
    for sname, Scaler in SCALERS.items():
        Xs = Scaler().fit_transform(F)
        for k in K_RANGE:
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
            lab = km.labels_
            row = {
                "scaler": sname,
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(Xs[idx], lab[idx]),
                "ari": adjusted_rand_score(y, lab),
                "nmi": normalized_mutual_info_score(y, lab),
                "purity": purity(y, lab),
                "max_cluster_share": np.bincount(lab).max() / len(y),
            }
            rows.append(row)
            print(f"{sname:8s} k={k}  silhouette={row['silhouette']:.3f}  "
                  f"ARI={row['ari']:.3f}  purity={row['purity']:.3f}  "
                  f"biggest cluster={row['max_cluster_share']:.0%}")
            if best is None or row["ari"] > best[0]["ari"]:
                best = (row, lab)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ecg_tuning_scaler_k.csv", index=False)

    best_row, best_lab = best
    pd.DataFrame([best_row]).to_csv(RESULTS_DIR / "ecg_tuning_best.csv", index=False)
    names = pd.Series(y).map(CLASS_NAMES)
    ct = make_crosstab(names, best_lab, list(CLASS_NAMES.values()))
    ct.to_csv(RESULTS_DIR / "ecg_tuning_crosstab_best.csv")
    print(f"\nชุดที่ ARI สูงสุด: scaler={best_row['scaler']} k={best_row['k']} "
          f"ARI={best_row['ari']:.3f} purity={best_row['purity']:.3f}")


def tune_stability(df):
    y = df["label"].to_numpy()
    Xs = StandardScaler().fit_transform(df[FEATURE_COLS])

    rows = []
    for init in INITS:
        for n_init in N_INITS:
            for seed in range(N_SEEDS):
                km = KMeans(n_clusters=5, init=init, n_init=n_init,
                            random_state=seed).fit(Xs)
                rows.append({
                    "init": init, "n_init": n_init, "seed": seed,
                    "inertia": km.inertia_,
                    "ari": adjusted_rand_score(y, km.labels_),
                    "purity": purity(y, km.labels_),
                })
            print(f"init={init:9s} n_init={n_init:2d} เสร็จ")
    stab = pd.DataFrame(rows)
    stab.to_csv(RESULTS_DIR / "ecg_tuning_stability.csv", index=False)

    summary = stab.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        ari_mean=("ari", "mean"), ari_std=("ari", "std"),
        purity_mean=("purity", "mean"),
    ).reset_index()
    summary.to_csv(RESULTS_DIR / "ecg_tuning_params.csv", index=False)
    print("\nสรุป init x n_init (10 seeds):")
    print(summary.round(3).to_string(index=False))


def main():
    ensure_dirs()
    df = load_features()
    print("== A) scaler x k ==")
    tune_scaler_k(df)
    print("\n== B) init x n_init (ความนิ่งของผล) ==")
    tune_stability(df)


if __name__ == "__main__":
    main()
