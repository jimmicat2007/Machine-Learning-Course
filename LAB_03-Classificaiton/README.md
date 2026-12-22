# ML-02 Decision Tree (ECG)

โปรเจกต์ Python ที่ใช้ Decision Tree จำแนกชนิดการเต้นของหัวใจ 5 คลาสจากสัญญาณ ECG โดยตรง ครอบคลุมการโหลดข้อมูล การแบ่ง train/test การฝึกโมเดล 2 แบบ (baseline และ balanced) การวัดผล และการวิเคราะห์ feature importance

## ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
|---|---|
| ชุดข้อมูล | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) ใช้ไฟล์ `mitbih_train.csv` (ดัดแปลงจาก MIT-BIH Arrhythmia Database) |
| จำนวนตัวอย่าง | 87,554 การเต้นของหัวใจ 1 แถวต่อ 1 การเต้น |
| Features | สัญญาณดิบ 187 จุด (125 Hz) รวมศูนย์ที่เติมท้าย ไม่สกัด feature และไม่ scaling |
| คลาส | N (0) ปกติ 72,471 · S (1) supraventricular ectopic 2,223 · V (2) ventricular ectopic 5,788 · F (3) fusion 641 · Q (4) ไม่ทราบชนิด 6,431 |
| การแบ่งข้อมูล | train 80% (70,043) / test 20% (17,511), stratified, random_state=42 |
| Algorithm | `DecisionTreeClassifier`, max_depth=15, min_samples_leaf=5, random_state=42 (criterion เป็นค่าเริ่มต้น gini) |
| Models | **baseline** (ไม่ถ่วงน้ำหนัก) และ **balanced** (`class_weight="balanced"`) |

## โครงสร้างโปรเจกต์

```
Decision_Tree/
├── Disicion_Tree.py         # รันทั้งโปรเจกต์
├── mitbih_train.csv         # ข้อมูลดิบ (ดาวน์โหลดเอง)
├── confusion_matrix.png     # ผลลัพธ์: confusion matrix ของทั้งสองโมเดล
├── feature_importance.png   # ผลลัพธ์: feature importance ของโมเดล balanced
└── README.md
```

## ประสิทธิภาพการจำแนก (test set)

| โมเดล | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| ทายทุกการเต้นเป็น N (เส้นเปรียบเทียบ) | 0.828 | 0.166 | 0.200 | 0.181 |
| Decision Tree baseline | **0.961** | **0.884** | 0.771 | **0.818** |
| Decision Tree balanced | 0.902 | 0.640 | **0.857** | 0.708 |

### ผลรายคลาส

| คลาส | จำนวนใน test | Baseline P / R / F1 | Balanced P / R / F1 |
|---|---|---|---|
| N | 14,494 | 0.969 / 0.989 / 0.979 | 0.985 / 0.905 / 0.943 |
| S | 445 | 0.854 / 0.591 / 0.699 | 0.337 / 0.775 / 0.470 |
| V | 1,158 | 0.897 / 0.831 / 0.863 | 0.730 / 0.877 / 0.796 |
| F | 128 | 0.733 / 0.516 / 0.606 | 0.303 / 0.773 / 0.435 |
| Q | 1,286 | 0.964 / 0.929 / 0.947 | 0.844 / 0.953 / 0.895 |

![Confusion matrix: baseline และ balanced](confusion_matrix.png)

*Confusion matrix (normalize ตาม label จริง ค่าในแนวทแยงคือ recall)*

**สรุป:** ทั้งสองโมเดลดีกว่าการทายเป็น N ทั้งหมด การเลือกใช้ขึ้นกับเป้าหมาย

- **baseline** ได้ accuracy และ macro F1 สูงกว่า แต่พลาดคลาส S ประมาณ 41% และ F ประมาณ 48% โดยส่วนใหญ่ทายเป็น N
- **balanced** จับคลาสหายากได้มากขึ้น (recall ของ S 0.59 → 0.78 และ F 0.52 → 0.77) แลกกับ precision ที่ลดลงมาก การเต้นแบบ N จำนวน 665 ครั้งถูกทายเป็น S

## Feature importance (โมเดล balanced)

![Feature importance ของโมเดล balanced](feature_importance.png)

*ความสำคัญของแต่ละจุดสัญญาณ คำนวณจากการลด impurity*

5 อันดับแรกคือจุดที่ 3, 87, 0, 36 และ 25 (ประมาณ 0.02, 0.70, 0.00, 0.29 และ 0.20 วินาทีจากต้นแถว) ช่วงต้นของสัญญาณมีบทบาทมาก ส่วนช่วงท้ายแทบเป็นศูนย์ ซึ่งน่าจะเพราะส่วนใหญ่เป็นศูนย์ที่เติมไว้

## การติดตั้ง

ดาวน์โหลด `mitbih_train.csv` จาก Kaggle แล้ววางไว้ในโฟลเดอร์เดียวกับสคริปต์ (ไฟล์มีขนาดเกินขีดจำกัด 100 MB ของ GitHub จึงไม่อัปโหลดขึ้น repository)

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn
python Disicion_Tree.py
```

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib scikit-learn
.\.venv\Scripts\python.exe Disicion_Tree.py
```

ทดสอบกับ Python 3.12, scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6, Matplotlib 3.11.2

## ข้อจำกัด

- แบ่ง train/test แบบสุ่มรายการเต้น การเต้นจากผู้ป่วยคนเดียวกันจึงอาจอยู่ทั้งสองชุด ผลอาจสูงกว่าเมื่อใช้กับผู้ป่วยใหม่
- ยังไม่ได้ปรับ hyperparameter หรือทำ cross-validation
- ยังไม่ได้ทดสอบกับ `mitbih_test.csv`
- accuracy บน train คือ 0.974 (baseline) และ 0.929 (balanced)

## เทียบกับ K-Means

K-Means ในโปรเจกต์ก่อนหน้าได้ purity 0.828 เท่ากับการทายเป็น N ทั้งหมด ส่วน Decision Tree ได้ accuracy สูงกว่าค่านั้น แต่เทียบกันตรง ๆ ไม่ได้ เพราะ Decision Tree เป็น supervised ใช้สัญญาณดิบ 187 จุดและวัดบน test set ส่วน K-Means เป็น unsupervised ใช้ feature 9 ตัว

## เอกสารอ้างอิง

[1] Fazeli, S. (2018). ECG Heartbeat Categorization Dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In 2018 IEEE ICHI, pp. 443–444. arXiv:1805.00794.

[3] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 20(3), pp. 45–50.

[4] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, pp. 2825–2830.
