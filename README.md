# Analisis Sentimen Tiga Kelas & Deteksi Sarkasme Komentar YouTube Program MBG (Teori Appraisal + BiLSTM)

Repositori proyek mata kuliah **Jaringan Syaraf Tiruan (Informatika, Universitas Jenderal Soedirman)**.

**Anggota Kelompok:**
- **Zaki Fatah Alfikri** (`H1D024124`)
- **Ermas Muhammad Syatafa** (`H1D024030`)
- **Aditya Alfandy** (`H1D024103`)
- **Muhammad Robin Mubarok Najlakhosyaf** (`H1D024005`)

---

## Ringkasan Pembaruan (InSet Lexicon -> Teori Appraisal)

Pelabelan tahap awal menggunakan *InSet Lexicon* setelah penghapusan *stopword* Sastrawi menghilangkan penanda negasi (`tidak`, `bukan`, `jangan`) dan konjungsi kontras (`tapi`, `padahal`), serta gagal menangkap sarkasme (98 dari 152 komentar sarkastik salah dilabeli Positif).

Pembaruan ini menerapkan **Teori Appraisal** (*Attitude*, *Engagement*, *Graduation*) dan melatih ulang arsitektur **BiLSTM** (347.011 parameter dengan `mask_zero=True`) menggunakan **Stratified 5-Fold Cross Validation**.

### Perbandingan Kinerja 5-Fold CV

| Skenario Eksperimen | Accuracy | Macro F1 | Weighted F1 | Sarkasme -> Negatif (152) | Sarkasme Salah -> Positif |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_inset` (LR=0,001, tanpa mask) | 74,66% | 0,6528 | 0,7444 | 45/152 (29,6%) | 105 (69,1%) |
| `exp1_appraisal_lr001` (LR=0,001, mask) | 71,82% | 0,7041 | 0,7163 | 121/152 (79,6%) | 15 (9,9%) |
| `exp2_appraisal_lr0001` (LR=0,0001, mask) | 69,24% | 0,6680 | 0,6854 | 123/152 (80,9%) | 21 (13,8%) |
| `exp3_appraisal_cw` (LR=0,001 + Class Weight) | **72,58%** | **0,7162** | **0,7267** | **117/152 (77,0%)** | **20 (13,2%)** |

---

## Struktur Berkas Repositori

### 1. Kode Pelatihan, Pelabelan & Visualisasi
- `appraisal_labeling.py` — pra-pemrosesan sadar-Appraisal dan pelabelan ulang dataset (`dataset_mbg_siap_pakai_appraisal.csv` & `dataset_mbg_appraisal_detail.csv`).
- `train_bilstm_appraisal.py` — pelatihan ulang 4 skenario BiLSTM dengan Stratified 5-Fold CV dan ekspor model terbaik (`best_bilstm_appraisal.keras`).
- `generate_figures.py` — pembuat 7 grafik evaluasi pada folder `figures/`.
- `Pelatihan_BiLSTM_Appraisal.ipynb` — *notebook* terpadu alur kerja dari pelabelan hingga uji prediksi komentar sarkasme.

### 2. Dataset
- `dataset_mbg_siap_pakai_appraisal.csv` — dataset latih siap pakai (4.968 baris, 5 kolom: `comment_id`, `comment`, `text_clean`, `label`, `label_encoded`).
- `dataset_mbg_appraisal_detail.csv` — dataset audit dengan skor subsistem *Attitude*, *Engagement*, *Graduation*, dan kolom `is_sarcasm`.
- `dataset_mbg_siap_pakai.csv` — dataset acuan tahap 1 (diperlukan saat menjalankan ulang skrip pelabelan dan perbandingan *baseline*).

### 3. Model, Hasil Evaluasi & Grafik
- `best_bilstm_appraisal.keras` & `tokenizer_appraisal.json` — model BiLSTM terbaik (`exp3_appraisal_cw`) dan *tokenizer* Keras siap inferensi.
- `results_bilstm_appraisal.json` — metrik lengkap 5-Fold CV, *confusion matrix*, dan prediksi *out-of-fold*.
- `figures/` — gambar grafik evaluasi (`fig1_tahapan_penelitian.png` s.d. `fig7_deteksi_sarkasme.png`).

---

## Menjalankan Ulang Secara Lokal

```bash
python appraisal_labeling.py
python train_bilstm_appraisal.py
python generate_figures.py
```
