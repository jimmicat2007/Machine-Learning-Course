"""ขั้นที่ 3: Elbow + K-Means (k = 5 และ 2) + PCA

ผลลัพธ์:
  results/ecg_elbow.csv           inertia และ silhouette ที่ k = 2-10
  results/ecg_cluster_result.csv  label จริง + กลุ่มที่ได้ (k=5, k=2) + PC1, PC2
  results/ecg_pca_variance.csv    สัดส่วน variance ที่ PC1, PC2 อธิบายได้
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from load_data import (
    FEATURE_COLS, RESULTS_DIR, SEED, ensure_dirs, load_features, sample_index,
)

K_RANGE = range(2, 11)


def main():
    ensure_dirs()
    df = load_features()
    y = df["label"].to_numpy()
    X = StandardScaler().fit_transform(df[FEATURE_COLS])
    idx = sample_index(len(X))

    # --- Elbow + silhouette (k = 2-10) ---
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        sil = silhouette_score(X[idx], km.labels_[idx])
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        print(f"k={k:2d}  inertia={km.inertia_:,.0f}  silhouette={sil:.3f}")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ecg_elbow.csv", index=False)

    # --- K-Means สองโมเดล: k=5 (N,S,V,F,Q) และ k=2 (ปกติ vs ผิดปกติ) ---
    out = pd.DataFrame({"label": y})
    for k in (5, 2):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        out[f"cluster_k{k}"] = km.labels_

    # --- PCA 2 มิติ (ไว้วาดกราฟ) ---
    pca = PCA(n_components=2, random_state=SEED)
    pcs = pca.fit_transform(X)
    out["PC1"], out["PC2"] = pcs[:, 0], pcs[:, 1]
    out.to_csv(RESULTS_DIR / "ecg_cluster_result.csv", index=False)

    var = pca.explained_variance_ratio_
    pd.DataFrame({"component": ["PC1", "PC2"], "explained_variance": var}).to_csv(
        RESULTS_DIR / "ecg_pca_variance.csv", index=False
    )
    print(f"\nPCA: PC1 + PC2 อธิบาย variance ได้ {var.sum():.1%}")


if __name__ == "__main__":
    main()
