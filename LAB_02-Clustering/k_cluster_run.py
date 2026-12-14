"""รันทั้งโปรเจกต์ตามลำดับ

    python k_cluster_run.py
"""
import importlib
import time

STEPS = [
    ("ขั้นที่ 1: โหลดข้อมูล", "load_data"),
    ("ขั้นที่ 2: ตัดศูนย์ท้ายแถว + สกัด feature", "preprocess"),
    ("ขั้นที่ 3: Elbow + K-Means + PCA", "k_mean"),
    ("ขั้นที่ 4: วัดผล", "evaluation"),
    ("ขั้นที่ 5: ปรับพารามิเตอร์", "tune_kmean"),
    ("ขั้นที่ 6: วาดกราฟ", "plot_result"),
]


def main():
    t0 = time.time()
    for title, module in STEPS:
        print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
        t = time.time()
        importlib.import_module(module).main()
        print(f"({time.time() - t:.0f} วินาที)")
    print(f"\nเสร็จทั้งหมดใน {time.time() - t0:.0f} วินาที")
    print("ผลลัพธ์: โฟลเดอร์ results/ (.csv) และ figures/ (.png)")


if __name__ == "__main__":
    main()
