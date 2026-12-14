"""ขั้นที่ 1: โหลดข้อมูล MIT-BIH และเก็บค่าคงที่ที่ทุกไฟล์ใช้ร่วมกัน

- Dataset/mitbih_train.csv ไม่มีหัวคอลัมน์ (ต้องอ่านด้วย header=None)
- คอลัมน์ 0-186 = สัญญาณ ECG 187 จุด, คอลัมน์ 187 = label (0-4)
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def find_data_path():
    """หา mitbih_train.csv ได้ทั้งใน Dataset/ และโฟลเดอร์เดียวกับไฟล์ .py"""
    candidates = [
        BASE_DIR / "Dataset" / "mitbih_train.csv",
        BASE_DIR / "mitbih_train.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


DATA_PATH = find_data_path()
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

FS = 125          # sampling rate (Hz)
SEED = 42         # ใช้ค่าเดียวกันทุกที่ เพื่อให้ผลซ้ำได้
SIL_SAMPLE = 5000  # silhouette คำนวณจากการสุ่ม 5,000 การเต้น (ทั้งชุดช้าเกินไป)
CLASS_NAMES = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}
FEATURE_COLS = [
    "rr_interval", "mean", "std", "skewness", "kurtosis",
    "line_length", "peak_position", "peak_width", "late_max",
]


def ensure_dirs():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def load_mitbih(path=DATA_PATH):
    """คืนค่า X (จำนวนการเต้น x 187) และ y (label 0-4)"""
    if not Path(path).exists():
        raise FileNotFoundError(
            "ไม่พบไฟล์ mitbih_train.csv\n"
            f"โฟลเดอร์ที่โค้ดอยู่: {BASE_DIR}\n"
            "ให้วางไฟล์ไว้ที่ใดที่หนึ่งนี้:\n"
            f"  1) {BASE_DIR / 'Dataset' / 'mitbih_train.csv'}\n"
            f"  2) {BASE_DIR / 'mitbih_train.csv'}"
        )
    df = pd.read_csv(path, header=None)
    X = df.iloc[:, :-1].to_numpy()
    y = df.iloc[:, -1].to_numpy().astype(int)
    return X, y


def load_features():
    """อ่าน results/ecg_features.csv (ได้จากขั้นที่ 2)"""
    path = RESULTS_DIR / "ecg_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบ {path} ให้รัน preprocess.py ก่อน")
    return pd.read_csv(path)


def sample_index(n, size=SIL_SAMPLE):
    """ดัชนีที่สุ่มไว้ใช้คำนวณ silhouette (ชุดเดิมทุกครั้ง)"""
    rng = np.random.default_rng(SEED)
    return rng.choice(n, size=min(size, n), replace=False)


def main():
    X, y = load_mitbih()
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("missing:", int(np.isnan(X).sum()))
    print("value range:", X.min(), "-", X.max())

    print("\nจำนวนต่อคลาส:")
    counts = np.bincount(y)
    for k, c in enumerate(counts):
        print(f"  {k} ({CLASS_NAMES[k]}): {c:,}  ({c / len(y):.1%})")

    # baseline purity = ทายว่าทุกการเต้นเป็นคลาสที่มีมากที่สุด
    print(f"\nbaseline purity: {counts.max() / len(y):.3f}")


if __name__ == "__main__":
    main()
