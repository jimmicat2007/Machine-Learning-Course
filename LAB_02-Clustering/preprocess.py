"""ขั้นที่ 2: ตัดศูนย์ท้ายแถว + สกัด 9 feature

ผลลัพธ์:
  results/ecg_features.csv    9 feature + label (1 แถวต่อ 1 การเต้น)
  results/ecg_raw_sample.csv  ตัวอย่างสัญญาณดิบ 3 การเต้นต่อคลาส (ไว้วาดกราฟ)

หมายเหตุ: ข้อมูลถูก resample และ normalize 0-1 มาแล้ว จึงไม่กรองสัญญาณเพิ่ม
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from load_data import (
    CLASS_NAMES, FEATURE_COLS, FS, RESULTS_DIR, SEED, ensure_dirs, load_mitbih,
)


def trim_trailing_zeros(x):
    """ตัดศูนย์ที่เติมท้ายแถวออก (เหลือสัญญาณจริง)"""
    nz = np.flatnonzero(x)
    if nz.size == 0:
        return x[:1]
    return x[: nz[-1] + 1]


def qrs_width(s, peak):
    """ความกว้างของยอดหลัก (วินาที) วัดที่ครึ่งหนึ่งของความสูงยอด

    เริ่มจากตำแหน่งยอด แล้วขยายซ้าย-ขวาตราบใดที่สัญญาณยังสูงกว่าเกณฑ์
    เกณฑ์ = ค่าต่ำสุด + 0.5 x (ค่ายอด - ค่าต่ำสุด)
    """
    thr = s.min() + 0.5 * (s[peak] - s.min())
    left = peak
    while left > 0 and s[left - 1] >= thr:
        left -= 1
    right = peak
    while right < len(s) - 1 and s[right + 1] >= thr:
        right += 1
    return (right - left + 1) / FS


def _finite(v):
    return float(v) if np.isfinite(v) else 0.0


def extract_features(s):
    """สกัด 9 feature จากสัญญาณ 1 การเต้น (ตัดศูนย์ท้ายแล้ว)"""
    n = len(s)
    peak = int(np.argmax(s))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # สัญญาณคงที่ -> skew/kurtosis เป็น nan
        sk = skew(s)
        ku = kurtosis(s)
    return [
        n / FS,                         # rr_interval: ความยาวสัญญาณ (วินาที)
        float(s.mean()),                # mean
        float(s.std()),                 # std
        _finite(sk),                    # skewness
        _finite(ku),                    # kurtosis
        float(np.abs(np.diff(s)).sum()),  # line_length: ผลรวมการเปลี่ยนแปลงของสัญญาณ
        peak / FS,                      # peak_position: ตำแหน่งยอด (วินาที)
        qrs_width(s, peak),             # peak_width: ความกว้าง QRS (วินาที)
        float(s[int(0.6 * n):].max()),  # late_max: ค่าสูงสุดช่วงท้าย 40% (ช่วง T-wave)
    ]


def main():
    ensure_dirs()
    X, y = load_mitbih()

    rows = [extract_features(trim_trailing_zeros(x)) for x in X]
    feat = pd.DataFrame(rows, columns=FEATURE_COLS)
    feat["label"] = y
    feat.to_csv(RESULTS_DIR / "ecg_features.csv", index=False)

    # ตัวอย่างสัญญาณดิบสำหรับกราฟที่ 1
    rng = np.random.default_rng(SEED)
    idx = np.concatenate(
        [rng.choice(np.flatnonzero(y == c), 3, replace=False) for c in CLASS_NAMES]
    )
    sample = pd.DataFrame(X[idx])
    sample["label"] = y[idx]
    sample.to_csv(RESULTS_DIR / "ecg_raw_sample.csv", index=False)

    n_pts = feat["rr_interval"] * FS
    print(f"ความยาวสัญญาณหลังตัดศูนย์ (จุด): min={n_pts.min():.0f} "
          f"median={n_pts.median():.0f} max={n_pts.max():.0f}")
    print("\nค่าเฉลี่ยของแต่ละ feature แยกตามคลาส:")
    mean_by_class = feat.groupby("label")[FEATURE_COLS].mean().round(3)
    mean_by_class.index = [CLASS_NAMES[i] for i in mean_by_class.index]
    print(mean_by_class.to_string())
    print(f"\nบันทึก {RESULTS_DIR / 'ecg_features.csv'} ({len(feat):,} แถว)")


if __name__ == "__main__":
    main()
