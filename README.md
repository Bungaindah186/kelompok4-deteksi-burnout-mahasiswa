# Deteksi Dini Burnout Mahasiswa Berdasarkan Kebiasaan Digital dan Kualitas Tidur

Tugas Besar Mata Kuliah Data Mining, Program Studi Informatika, Departemen Teknik Elektronika, Fakultas Teknik, Universitas Negeri Padang (Desember 2026).

**Kelompok 4**
- Bunga Indah (24343003)
- Rifka Novira Azzahra (24343047)
- Firnanda Rizki Pratama. Mt (24343008)

**Dosen pengampu:** Dr. Yeka Hendriyani, S.Kom., M.Kom.

## Deskripsi proyek
Proyek ini membangun model **klasifikasi** untuk memprediksi apakah seorang pelajar/mahasiswa merasa burnout (`feels_burned_out`) dari kebiasaan hariannya: jam tidur, waktu layar, media sosial, olahraga, kafein, jam belajar, IPK, dan atribut lain. Hasilnya diterjemahkan menjadi tingkat risiko (tinggi, sedang, rendah) yang dapat dipakai konselor kampus untuk menentukan siapa yang ditawari pendampingan lebih dahulu. Alur kerja mengikuti enam fase CRISP-DM.

**Catatan penting tentang data.** Dataset adalah **data sintetis** (dibangkitkan komputer, bukan dari individu nyata) menurut halaman Kaggle-nya. Karena itu hasil proyek ini merupakan penerapan metode data mining, bukan temuan tentang mahasiswa sesungguhnya.

## Dataset
- Nama: *Student Sleep, Screen Time & Mental Health 2026*
- Pengunggah: uditjain13 (Kaggle), lisensi **CC0: Public Domain**
- Tautan: https://www.kaggle.com/datasets/uditjain13/student-sleep-screen-time-and-mental-health-2026
- Ukuran: 3.000 baris × 15 kolom, tanpa nilai hilang dan tanpa baris duplikat
- Label: `feels_burned_out` (2.039 burnout = 68,0%; 961 tidak = 32,0%)

## Metode singkat
- **Skenario A:** semua atribut kecuali `student_id` dan `gender`, termasuk stres dan kecemasan. Hasilnya 100% karena label identik dengan `stress_level ≥ 7` (kebocoran label), sehingga tidak dipakai untuk kesimpulan.
- **Skenario B (utama):** tanpa stres dan kecemasan, hanya kebiasaan dan catatan akademik (10 atribut).
- **Model:** Baseline (kelas mayoritas), Decision Tree, Naive Bayes, k-NN, dan Regresi Logistik.
- **Validasi:** pembagian 75% latih : 25% uji (stratified), validasi silang 5-fold pada data latih, `random_state = 42`. Praproses berada di dalam `Pipeline` agar tidak terjadi kebocoran data.
- **Model terpilih:** Regresi Logistik dengan threshold 0,55 (dipilih dari prediksi out-of-fold pada data latih). Data uji dipakai sekali.

## Hasil utama (data uji, n = 750)
| Metrik | Nilai | Interval kepercayaan 95% (bootstrap) |
|---|---|---|
| Recall kelas burnout | 0,863 | 0,835–0,895 |
| Precision kelas burnout | 0,816 | 0,782–0,849 |
| Accuracy | 0,775 | 0,744–0,808 |
| ROC-AUC | 0,831 | 0,800–0,866 |

Dalam frekuensi alami: dari 510 mahasiswa yang burnout, 440 terdeteksi dan 70 terlewat; dari 539 yang ditandai, 99 ternyata tidak burnout. Baseline (menandai semua orang) memiliki precision 0,68 dan accuracy 0,68.

Tingkat risiko pada data uji: tinggi 300 orang (92% burnout), sedang 239 orang (69%), rendah 211 orang (33%).

## Cara menjalankan
1. Pasang Python 3.10 atau lebih baru, lalu pasang pustaka:
   ```bash
   pip install -r requirements.txt
   ```
2. Pastikan berkas `student_sleep_mental_health_2026.csv` berada di folder yang sama dengan notebook.
3. Buka `Kelompok_4_Notebook_DataMining.ipynb` di Jupyter Notebook atau JupyterLab, lalu pilih **Run All Cells** (dari atas ke bawah).
4. Notebook akan membuat folder `figs/`, berkas `results.json`, dan model `model_burnout_logreg.joblib`.

Versi yang dipakai saat analisis: Python 3.12, scikit-learn 1.9.1, pandas 3.0.6, matplotlib 3.11.2. Versi lain dapat menggeser angka pada desimal ketiga.

## Contoh penggunaan model
Setelah notebook dijalankan, model tersimpan di `model_burnout_logreg.joblib` dan dapat dipakai untuk memberi skor risiko burnout pada data baru. Kolom masukan harus sama dengan di bawah ini (`uses_sleep_app` berisi 0 atau 1).

```python
import joblib
import pandas as pd

model = joblib.load("model_burnout_logreg.joblib")   # dibuat saat notebook dijalankan
THRESHOLD, HIGH = 0.55, 0.85                          # batas risiko sedang dan tinggi

mahasiswa = pd.DataFrame([{
    "age": 20, "education_level": "Undergraduate",
    "avg_sleep_hours": 6.0, "screen_time_hours": 8.0, "social_media_hours": 4.0,
    "study_hours_per_day": 3.0, "exercise_hours_per_week": 0.5,
    "caffeine_drinks_per_day": 3, "gpa": 3.0, "uses_sleep_app": 0,
}])

skor = model.predict_proba(mahasiswa)[:, 1]
mahasiswa["skor_risiko"] = skor.round(3)
mahasiswa["tingkat_risiko"] = ["Tinggi" if s >= HIGH else "Sedang" if s >= THRESHOLD else "Rendah" for s in skor]
print(mahasiswa[["skor_risiko", "tingkat_risiko"]])
```

Contoh keluaran:
```
   skor_risiko tingkat_risiko
0        0.975         Tinggi
```

Aturan tingkat risiko: skor ≥ 0,85 = **Tinggi**, 0,55 sampai di bawah 0,85 = **Sedang**, di bawah 0,55 = **Rendah**. Skor ini hanya penyaring awal untuk menawarkan dukungan, bukan diagnosis.

## Kode inti (Pipeline tanpa kebocoran data)
```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

NUM_B = ["age", "avg_sleep_hours", "screen_time_hours", "social_media_hours", "study_hours_per_day",
         "exercise_hours_per_week", "caffeine_drinks_per_day", "gpa", "uses_sleep_app"]

pre = ColumnTransformer([
    ("num", StandardScaler(), NUM_B),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["education_level"])])
model = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=2000, random_state=42))])

idx_tr, idx_te = train_test_split(df.index, test_size=0.25, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cross_validate(model, XB.loc[idx_tr], y.loc[idx_tr], cv=cv,
               scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
```

## Struktur folder
```
.
├── README.md
├── requirements.txt
├── Kelompok_4_Notebook_DataMining.ipynb   # seluruh analisis (CRISP-DM)
├── student_sleep_mental_health_2026.csv   # dataset (CC0)
├── results.json                           # semua angka yang dipakai di laporan
├── figs/                                  # grafik yang dipakai di laporan
└── model_burnout_logreg.joblib            # model tersimpan (dibuat saat notebook dijalankan)
```

## Pembagian kerja
| Anggota | Peran | Bagian utama |
|---|---|---|
| Bunga Indah | Koordinator dan komunikator (P1 + P5) | Ringkasan eksekutif, BAB I, BAB V 5.1–5.4, BAB VI, README, grafik keputusan |
| Rifka Novira Azzahra | Data engineer dan analis evaluasi (P2 + P4) | BAB III, BAB IV 4.3–4.4, BAB V 5.5, eksplorasi data dan uji akhir |
| Firnanda Rizki Pratama. Mt | Pemodel (P3) | BAB II 2.3, BAB IV 4.1–4.2 dan 4.5, pelatihan dan validasi model |

Bagian yang dikerjakan bersama: BAB II 2.1–2.2 dan 2.5, BAB VI 6.1, refleksi individu, dan presentasi. Riwayat commit di repositori ini menunjukkan kontribusi masing-masing anggota.

## Keterbatasan
- Data sintetis, sehingga hubungan antaratribut mencerminkan cara data dibangkitkan.
- Label burnout identik dengan `stress_level ≥ 7`, sehingga stres dan kecemasan dikeluarkan dari skenario utama.
- Kualitas tidur hanya diwakili durasi tidur dan pemakaian aplikasi tidur.
- Model tidak boleh dipakai untuk diagnosis, sanksi, atau keputusan akademik.

## Lisensi
Dataset: CC0 (Public Domain). Kode dan laporan: untuk keperluan akademik Tugas Besar Data Mining.
