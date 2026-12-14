"""ขั้นที่ 4: วัดผลการจัดกลุ่ม

ผลลัพธ์:
  results/ecg_evaluation.csv    Silhouette, Davies-Bouldin, ARI, NMI, Purity, baseline
  results/ecg_crosstab_k5.csv   label จริง (N,S,V,F,Q) x กลุ่มที่ได้
  results/ecg_crosstab_k2.csv   ปกติ/ผิดปกติ x กลุ่มที่ได้

baseline purity = purity ของโมเดลที่ทายว่าทุกการเต้นเป็นคลาสที่มีมากที่สุด (N)
ผลการจัดกลุ่มจะมีประโยชน์ก็ต่อเมื่อชนะค่านี้
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score, davies_bouldin_score,
    normalized_mutual_info_score, silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from load_data import (
    CLASS_NAMES, FEATURE_COLS, RESULTS_DIR, ensure_dirs, load_features, sample_index,
)


def purity(y_true, clusters):
    """สัดส่วนการเต้นที่อยู่ในคลาสส่วนใหญ่ของกลุ่มตัวเอง"""
    ct = pd.crosstab(np.asarray(clusters), np.asarray(y_true))
    return ct.max(axis=1).sum() / len(y_true)


def make_crosstab(truth_names, clusters, order):
    ct = pd.crosstab(
        pd.Series(truth_names, name="true"), pd.Series(clusters, name="cluster")
    )
    return ct.reindex(order)


def main():
    ensure_dirs()
    df = load_features()
    res = pd.read_csv(RESULTS_DIR / "ecg_cluster_result.csv")
    y = df["label"].to_numpy()
    y_bin = (y != 0).astype(int)  # 0 = ปกติ (N), 1 = ผิดปกติ (S,V,F,Q)

    X = StandardScaler().fit_transform(df[FEATURE_COLS])
    idx = sample_index(len(X))

    models = [
        ("K-Means k=5", "cluster_k5", y, "N,S,V,F,Q"),
        ("K-Means k=2", "cluster_k2", y_bin, "Normal vs Abnormal"),
    ]
    rows = []
    for name, col, truth, against in models:
        c = res[col].to_numpy()
        rows.append({
            "model": name,
            "against": against,
            "silhouette": silhouette_score(X[idx], c[idx]),
            "davies_bouldin": davies_bouldin_score(X, c),
            "ari": adjusted_rand_score(truth, c),
            "nmi": normalized_mutual_info_score(truth, c),
            "purity": purity(truth, c),
            "baseline_purity": np.bincount(truth).max() / len(truth),
        })
    ev = pd.DataFrame(rows)
    ev.to_csv(RESULTS_DIR / "ecg_evaluation.csv", index=False)
    print(ev.round(3).to_string(index=False))

    names5 = pd.Series(y).map(CLASS_NAMES)
    ct5 = make_crosstab(names5, res["cluster_k5"], list(CLASS_NAMES.values()))
    ct5.to_csv(RESULTS_DIR / "ecg_crosstab_k5.csv")

    names2 = pd.Series(y_bin).map({0: "Normal", 1: "Abnormal"})
    ct2 = make_crosstab(names2, res["cluster_k2"], ["Normal", "Abnormal"])
    ct2.to_csv(RESULTS_DIR / "ecg_crosstab_k2.csv")

    print("\nCrosstab k=5 (แถว = label จริง, คอลัมน์ = กลุ่ม):")
    print(ct5.to_string())


if __name__ == "__main__":
    main()
