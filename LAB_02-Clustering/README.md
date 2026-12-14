# ML-02-Clustering (ECG)

ECG Clustering เป็นโปรเจกต์ Python ที่ใช้ K-Means จัดกลุ่มการเต้นของหัวใจตามรูปร่างและจังหวะของคลื่น ECG ครอบคลุมการโหลดข้อมูล การตัดศูนย์ที่เติมท้ายสัญญาณ การสกัด feature การจัดกลุ่ม การวัดผล และการปรับพารามิเตอร์ ผลลัพธ์ถูกบันทึกเป็นไฟล์ `.csv` และแสดงเป็นกราฟ

## ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
|---|---|
| ชุดข้อมูล | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) ใช้ไฟล์ `mitbih_train.csv` (ดัดแปลงจาก MIT-BIH Arrhythmia Database) |
| จำนวนตัวอย่าง | 87,554 การเต้นของหัวใจ (single-lead) 1 แถวต่อ 1 การเต้น |
| ความยาวสัญญาณ | 187 จุด sampling rate 125 Hz (ประมาณ 1.5 วินาที) เติมศูนย์ท้ายแถวให้ยาวเท่ากัน |
| คลาส | N (0) ปกติ 72,471 · S (1) supraventricular ectopic 2,223 · V (2) ventricular ectopic 5,788 · F (3) fusion 641 · Q (4) ไม่ทราบชนิด 6,431 |
| Preprocessing | ข้อมูลถูกตัดเป็นรายการเต้น, resample และ normalize ให้อยู่ในช่วง 0–1 มาแล้ว จึงไม่กรองสัญญาณเพิ่ม และตัดศูนย์ที่เติมท้ายแถวออกก่อนสกัด feature |
| Features | 9 feature: RR interval (คำนวณจากความยาวสัญญาณ), mean, std, skewness, kurtosis, line length, peak position, peak width (ความกว้าง QRS), late max (ช่วง T-wave) |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means, n_init=10, random_state=42 |
| Models | k = 5 (N, S, V, F, Q) และ k = 2 (ปกติ vs ผิดปกติ) |
| การเลือก k | Elbow method (inertia) + silhouette score, k = 2–10 (silhouette คำนวณจากการสุ่ม 5,000 การเต้น) |
| Visualization | PCA ลดเหลือ 2 มิติ (PC1 + PC2 อธิบาย variance ได้ 57.5%) |

> นิยามของ peak width และ late max เขียนไว้ในฟังก์ชัน `extract_features` ของไฟล์ `preprocess.py`

## โครงสร้างโปรเจกต์

```
Clustering/
├── k_cluster_run.py   # รันทั้งโปรเจกต์
├── load_data.py       # ขั้นที่ 1: โหลด Dataset/mitbih_train.csv (+ ค่าคงที่ที่ใช้ร่วมกัน)
├── preprocess.py      # ขั้นที่ 2: ตัดศูนย์ท้ายแถว + สกัด feature -> results/ecg_features.csv
├── k_mean.py          # ขั้นที่ 3: elbow + K-Means + PCA -> results/ecg_cluster_result.csv
├── evaluation.py      # ขั้นที่ 4: วัดผล -> results/ecg_evaluation.csv
├── tune_kmean.py      # ขั้นที่ 5: ปรับพารามิเตอร์ K-Means -> results/ecg_tuning_*.csv
├── plot_result.py     # ขั้นที่ 6: อ่าน csv -> figures/*.png
├── requirements.txt   # Python packages
├── Dataset/           # ข้อมูลดิบ: mitbih_train.csv
├── results/           # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/           # ไฟล์กราฟ .png ทั้งหมด
```

## ประสิทธิภาพการจัดกลุ่ม

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity | Baseline purity |
|---|---|---|---|---|---|---|---|
| K-Means, k = 5 | N, S, V, F, Q | 0.240 | 1.277 | 0.048 | 0.063 | 0.828 | 0.828 |
| K-Means, k = 2 | ปกติ vs ผิดปกติ | 0.220 | 1.710 | 0.053 | 0.052 | 0.828 | 0.828 |

Baseline purity คือ purity ของโมเดลที่ทายว่าทุกการเต้นเป็น N (72,471 จาก 87,554 = 82.8%) ผลการจัดกลุ่มจะมีประโยชน์ก็ต่อเมื่อชนะค่านี้

**สรุป:** โมเดลทั้งสองไม่ชนะ baseline purity คลาส N มีจำนวนมาก และ K-Means แบ่ง N ออกเป็นทั้งห้ากลุ่ม แทนที่จะพบกลุ่มของ arrhythmia

![PCA: label จริง vs K-Means (k = 5)](figures/4_cluster_pca_k5.png)

*PCA: label จริง vs K-Means (k = 5) คลาสต่างๆ ซ้อนทับกันมาก*

## การปรับพารามิเตอร์ของ K-Means

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลที่ได้ |
|---|---|---|
| scaler | standard, minmax, robust | ไม่มี scaler ใดชนะ baseline purity (0.828) robust ที่ k = 4 ได้ ARI สูงสุด (0.164) แต่การเต้น 89% อยู่ในกลุ่มเดียว ส่วน standard และ minmax ได้ ARI ไม่เกิน 0.051 |
| n_clusters | 2, 3, 4, 5, 6 | ใช้ standard scaler silhouette สูงสุดที่ k = 5 (0.240) และ ARI ต่ำกว่า 0.05 ทุก k ส่วน robust ได้ silhouette สูงถึง 0.867 ที่ k = 2 แต่การเต้น 94.5% อยู่ในกลุ่มเดียว |
| n_init | 1, 10, 20 | n_init = 1 ไม่นิ่ง (inertia std ประมาณ 10,000 จาก 10 seed) ส่วน n_init ≥ 10 นิ่ง (std < 0.3) |
| init | k-means++, random | ที่ n_init ≥ 10 ได้ inertia เท่ากัน (ประมาณ 376,634) ไม่พบข้อได้เปรียบที่สม่ำเสมอในการทดลองนี้ |
| max_iter, algorithm | ตรึงไว้ที่ 300 และ lloyd | ไม่ได้ทดสอบ |

**สรุปการปรับพารามิเตอร์:** การปรับพารามิเตอร์ของ K-Means ไม่ทำให้กลุ่มที่ได้ตรงกับ label จริงมากขึ้น silhouette ที่สูง (robust scaler) ไม่ได้หมายถึงกลุ่มที่ตรงกับ label การปรับปรุง feature น่าจะได้ผลมากกว่าการปรับพารามิเตอร์ต่อ

![ผลของ scaler และ k](figures/9_tuning_scaler_k.png)

*ผลของ scaler และ k*

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้ง

### 1. ชุดข้อมูล

ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้ววางไฟล์นี้ไว้ (อีกสามไฟล์ไม่ได้ใช้):

```
Dataset/mitbih_train.csv
```

> ไฟล์ `mitbih_train.csv` มีขนาดประมาณ 411 MB เกินขีดจำกัด 100 MB ของ GitHub จึงไม่ต้องอัปโหลดไฟล์นี้ขึ้น repository (ให้ผู้ใช้ดาวน์โหลดเองจาก Kaggle)

### 2. macOS / Linux

รันคำสั่งต่อไปนี้จากโฟลเดอร์รากของโปรเจกต์ ใช้ Python 3.10 ขึ้นไป

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python k_cluster_run.py
```

### 3. Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe k_cluster_run.py
```

การรันทั้งหมดใช้เวลาประมาณ 2 นาที สามารถรันทีละขั้นได้ เช่น `python preprocess.py` แต่ขั้นที่ 3 เป็นต้นไปอ่านผลจากไฟล์ใน `results/` จึงต้องรันขั้นก่อนหน้าให้เสร็จก่อน

## สรุป

K-Means ที่ใช้ feature 9 ตัวซึ่งออกแบบเองไม่สามารถแยก arrhythmia ทั้ง 5 คลาสได้ และไม่ชนะ baseline purity 82.8% อย่างไรก็ตาม feature ที่ออกแบบมีข้อมูลที่ใช้ได้จริง เช่น ความกว้าง QRS ของการเต้นแบบ V (ประมาณ 0.20 วินาที) กว้างกว่าการเต้นแบบ N (ประมาณ 0.06 วินาที) เกือบ 4 เท่า แต่ label ของ dataset ขึ้นกับบริบท (เช่น การเต้นครั้งนั้นมาเร็วกว่าจังหวะปกติหรือไม่) ซึ่งหายไปเมื่อตัดการเต้นออกมาทีละครั้ง การใช้ feature ที่ดีขึ้น classifier แบบ supervised หรือใช้สัญญาณดิบจาก PhysioNet (เพื่อคำนวณ RR interval ก่อนและหลังการเต้นแต่ละครั้ง) อาจช่วยให้ผลดีขึ้น

## เอกสารอ้างอิง

[1] Fazeli, S. (2018). ECG Heartbeat Categorization Dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In 2018 IEEE International Conference on Healthcare Informatics (ICHI), pp. 443–444. arXiv:1805.00794.

[3] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 20(3), pp. 45–50.

[4] Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation, 101(23), pp. e215–e220.
