"""ขั้นที่ 6: อ่านไฟล์ .csv ใน results/ แล้ววาดกราฟ -> figures/*.png (12 รูป)"""
import matplotlib

matplotlib.use("Agg")  # วาดลงไฟล์ ไม่เปิดหน้าต่าง
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import (
    CLASS_NAMES, FEATURE_COLS, FIGURES_DIR, FS, RESULTS_DIR, SEED, ensure_dirs,
)

CLASS_ORDER = list(CLASS_NAMES.values())
COLORS = plt.get_cmap("tab10")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def read(name, **kw):
    return pd.read_csv(RESULTS_DIR / name, **kw)


def plot_crosstab(ct, title, fname):
    norm = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(1.3 * ct.shape[1] + 3.5, 0.8 * ct.shape[0] + 2.5))
    im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            p = norm.iat[i, j]
            ax.text(j, i, f"{ct.iat[i, j]:,}\n({p:.0%})", ha="center", va="center",
                    fontsize=8, color="white" if p > 0.5 else "black")
    ax.set_xticks(range(ct.shape[1]))
    ax.set_xticklabels(ct.columns)
    ax.set_yticks(range(ct.shape[0]))
    ax.set_yticklabels(ct.index)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="share of true class")
    save(fig, fname)


def plot_pca(res, cluster_col, truth, truth_names, var, title, fname):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(res), size=20000, replace=False)  # สุ่มจุดมาวาด ไม่งั้นช้าและทึบ
    sub = res.iloc[idx]
    t = truth[idx]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    for v in sorted(set(t)):
        m = t == v
        axes[0].scatter(sub["PC1"][m], sub["PC2"][m], s=4, alpha=0.5,
                        color=COLORS(int(v)), label=truth_names[v])
    axes[0].set_title("True labels")
    for c in sorted(sub[cluster_col].unique()):
        m = sub[cluster_col] == c
        axes[1].scatter(sub["PC1"][m], sub["PC2"][m], s=4, alpha=0.5,
                        color=COLORS(int(c)), label=f"cluster {c}")
    axes[1].set_title(title)
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.legend(markerscale=4, loc="best", fontsize=8)
    axes[0].set_ylabel("PC2")
    fig.suptitle(f"PCA (PC1 + PC2 explain {var:.1%} of variance)")
    save(fig, fname)


def fig1_raw_signal():
    s = read("ecg_raw_sample.csv")
    fig, axes = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    for c, ax in zip(CLASS_NAMES, axes):
        for _, row in s[s["label"] == c].iterrows():
            x = row.iloc[:-1].to_numpy(dtype=float)
            nz = np.flatnonzero(x)
            x = x[: nz[-1] + 1] if nz.size else x[:1]
            ax.plot(np.arange(len(x)) / FS, x)
        ax.set_ylabel(f"{CLASS_NAMES[c]} ({c})")
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title("Raw heartbeats (3 random beats per class, zero-padding removed)")
    save(fig, "1_raw_signal.png")


def fig2_feature_boxplot():
    df = read("ecg_features.csv")
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, col in zip(axes.ravel(), FEATURE_COLS):
        data = [df.loc[df["label"] == c, col] for c in CLASS_NAMES]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(CLASS_ORDER)
        ax.set_title(col)
    fig.suptitle("Features by true class (outliers hidden)")
    save(fig, "2_feature_boxplot.png")


def fig3_elbow():
    e = read("ecg_elbow.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(e["k"], e["inertia"], marker="o")
    axes[0].set_title("Elbow (inertia)")
    axes[1].plot(e["k"], e["silhouette"], marker="o", color="tab:orange")
    axes[1].set_title("Silhouette (5,000-beat sample)")
    for ax in axes:
        ax.set_xlabel("k")
    save(fig, "3_elbow.png")


def fig4_5_pca():
    res = read("ecg_cluster_result.csv")
    var = read("ecg_pca_variance.csv")["explained_variance"].sum()
    y = res["label"].to_numpy()
    plot_pca(res, "cluster_k5", y, CLASS_NAMES, var,
             "K-Means (k = 5)", "4_cluster_pca_k5.png")
    plot_pca(res, "cluster_k2", (y != 0).astype(int), {0: "Normal", 1: "Abnormal"},
             var, "K-Means (k = 2)", "5_cluster_pca_k2.png")


def fig6_7_crosstab():
    plot_crosstab(read("ecg_crosstab_k5.csv", index_col=0),
                  "True class vs K-Means cluster (k = 5)", "6_crosstab_k5.png")
    plot_crosstab(read("ecg_crosstab_k2.csv", index_col=0),
                  "Normal/Abnormal vs K-Means cluster (k = 2)", "7_crosstab_k2.png")


def fig8_evaluation():
    ev = read("ecg_evaluation.csv")
    metrics = ["silhouette", "ari", "nmi", "purity"]
    x = np.arange(len(metrics))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    for i, (_, r) in enumerate(ev.iterrows()):
        axes[0].bar(x + (i - 0.5) * w, [r[m] for m in metrics], w, label=r["model"])
    axes[0].axhline(ev["baseline_purity"].iloc[0], color="red", ls="--",
                    label="baseline purity (always N)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Silhouette", "ARI", "NMI", "Purity"])
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Higher is better")
    axes[1].bar(ev["model"], ev["davies_bouldin"], color=["tab:blue", "tab:orange"])
    axes[1].set_title("Davies-Bouldin (lower is better)")
    save(fig, "8_evaluation.png")


def fig9_tuning_scaler_k():
    t = read("ecg_tuning_scaler_k.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for s, g in t.groupby("scaler"):
        axes[0].plot(g["k"], g["silhouette"], marker="o", label=s)
        axes[1].plot(g["k"], g["ari"], marker="o", label=s)
    axes[0].set_title("Silhouette vs k")
    axes[1].set_title("ARI vs true labels vs k")
    for ax in axes:
        ax.set_xlabel("k")
        ax.legend()
    save(fig, "9_tuning_scaler_k.png")


def fig10_tuning_params():
    p = read("ecg_tuning_params.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    n_inits = sorted(p["n_init"].unique())
    for i, (init, g) in enumerate(p.groupby("init")):
        xs = np.arange(len(n_inits)) + (i - 0.5) * 0.1
        axes[0].errorbar(xs, g["inertia_mean"], yerr=g["inertia_std"], marker="o",
                         capsize=4, label=init)
        axes[1].errorbar(xs, g["ari_mean"], yerr=g["ari_std"], marker="o",
                         capsize=4, label=init)
    axes[0].set_title("Inertia (mean ± std over seeds)")
    axes[1].set_title("ARI (mean ± std over seeds)")
    for ax in axes:
        ax.set_xticks(range(len(n_inits)))
        ax.set_xticklabels(n_inits)
        ax.set_xlabel("n_init")
        ax.legend()
    save(fig, "10_tuning_params.png")


def fig11_tuning_stability():
    s = read("ecg_tuning_stability.csv")
    groups = [(k, g["inertia"].to_numpy()) for k, g in s.groupby(["init", "n_init"])]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.boxplot([g for _, g in groups])
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([f"{k[0]}\nn_init={k[1]}" for k, _ in groups], fontsize=8)
    ax.set_ylabel("Inertia")
    ax.set_title("Stability across 10 random seeds (smaller spread = more stable)")
    save(fig, "11_tuning_stability.png")


def fig12_crosstab_tuned():
    b = read("ecg_tuning_best.csv").iloc[0]
    plot_crosstab(read("ecg_tuning_crosstab_best.csv", index_col=0),
                  f"Best tuned: {b['scaler']} scaler, k = {int(b['k'])} "
                  f"(ARI {b['ari']:.3f})", "12_crosstab_tuned.png")


def main():
    ensure_dirs()
    fig1_raw_signal()
    fig2_feature_boxplot()
    fig3_elbow()
    fig4_5_pca()
    fig6_7_crosstab()
    fig8_evaluation()
    fig9_tuning_scaler_k()
    fig10_tuning_params()
    fig11_tuning_stability()
    fig12_crosstab_tuned()


if __name__ == "__main__":
    main()
