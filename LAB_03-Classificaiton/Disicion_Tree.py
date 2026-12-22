import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, f1_score)

CLASS_NAMES = {0: "N (Normal)", 1: "S (Supraventricular)", 2: "V (Ventricular)",
               3: "F (Fusion)", 4: "Q (Unknown)"}


df = pd.read_csv("mitbih_train.csv", header=None, dtype=np.float32)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].astype(int).values
print("shape:", X.shape)
print(pd.Series(y).map(CLASS_NAMES).value_counts(), "\n")


X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


results = {}
for name, kw in {"baseline": {}, "balanced": {"class_weight": "balanced"}}.items():
    t = time.time()
    clf = DecisionTreeClassifier(max_depth=15, min_samples_leaf=5, random_state=42, **kw)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    results[name] = (clf, pred)
    print(f"=== {name} (max_depth=15, min_samples_leaf=5) | {time.time()-t:.1f}s ===")
    print("accuracy :", round(accuracy_score(y_te, pred), 4))
    print("macro F1 :", round(f1_score(y_te, pred, average="macro"), 4))
    print(classification_report(y_te, pred, target_names=list(CLASS_NAMES.values()), digits=3))


fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (name, (clf, pred)) in zip(axes, results.items()):
    cm = confusion_matrix(y_te, pred, normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=["N", "S", "V", "F", "Q"]).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(f"Decision Tree - {name}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=130)


imp = results["balanced"][0].feature_importances_
plt.figure(figsize=(10, 3.5))
plt.plot(imp)
plt.xlabel("sample index in heartbeat (0-186)")
plt.ylabel("importance")
plt.title("Feature importance (balanced tree)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=130)
print("top-5 features:", np.argsort(imp)[::-1][:5])