# Evaluasi Perbandingan TF-IDF–SVM dan BERT untuk Klasifikasi Intent Layanan Perbankan serta Implementasinya pada Aplikasi Web

Skripsi ini membandingkan kedua model pada 77 intent berbahasa Inggris. Target demo minggu pertama adalah memuat pipeline TF-IDF–SVM di terminal laptop dan memprediksi satu pertanyaan dengan hasil yang sama seperti di Colab.

## Penyimpanan proyek

| Lokasi | Isi |
|---|---|
| Repo ini | Kode eksperimen, konfigurasi, manifes sumber, indeks pembagian, ringkasan audit, dan log penelitian |
| Drive · `data/raw/` | Berkas asli PolyAI |
| Drive · `data/processed/` | CSV fitting, validasi, dan test dengan ID baris |
| Drive · `models/` | Pipeline SVM dan checkpoint BERT |
| Drive · `results/` | Keluaran eksperimen dan bukti demo |

Backend FastAPI dan frontend Next.js mengikuti setelah pemilihan model. Baca [protokol audit](docs/audit-data.md) sebelum menyiapkan data. Keputusan metode dan hasil aktual dicatat di [log penelitian](LOGBOOK.md).

## Menutup pekerjaan dan menyiapkan rilis

| Kapan | Apa yang diperbarui |
|---|---|
| Satu perubahan kode selesai | Periksa lewat cara pemakaian yang terdampak, misalnya perintah terminal, sel notebook, endpoint, atau halaman web. Buat satu commit lokal dengan pesan yang menyebut perubahan. Perbaikan rutin cukup dicatat di pesan commit. |
| Cara menjalankan proyek berubah | Perbarui petunjuk di README ini dalam commit yang sama. Untuk Colab, sebutkan nama notebook, CPU atau GPU, langkah yang diklik, dan lokasi keluaran. Jika notebook memakai runner dari Drive, cocokkan salinan yang akan dijalankan dengan kode repo. |
| Eksperimen menghasilkan bukti atau ada keputusan metode | Tambahkan entri bertanggal di [log penelitian](LOGBOOK.md) bersama laporan ringkas dalam commit terkait. Catat konfigurasi, split dan seed yang dipakai, hasil aktual, alasan keputusan, serta lokasi bukti. Untuk model, sertakan nama berkas Drive dan SHA-256 agar versi yang dipakai bisa ditemukan lagi. |
| Satu tahap roadmap selesai | Cocokkan hasil dengan kolom “Kapan selesai” pada Roadmap Coding Banking77 di workspace skripsi. Centang tugas yang sudah terbukti, tautkan laporan atau entri logbook, lalu pindahkan penanda tugas aktif. Jika eksekusi Colab masih menunggu, centang persiapan kode dan biarkan hasil eksperimen terbuka. |
| Perlu versi tetap untuk bimbingan atau demo | Pilih commit yang sudah diuji. Bila perlu dirujuk kembali dengan sebuah nama, beri tag Git pada commit itu. Catatan rilis cukup memuat tag dan commit, kemampuan yang bisa didemokan, cara menjalankannya, hasil pemeriksaan, versi model atau tautan bukti, serta keterbatasan yang masih ada. Tag lokal dan publikasi GitHub Release merupakan langkah terpisah. |

**Contoh untuk tuning SVM.** Saat skrip dan notebook siap, commit kodenya beserta petunjuk Colab dan tandai “siap dijalankan di Colab” pada roadmap. Setelah run selesai, periksa 12 baris hasil serta kecocokan 2.000 prediksi setelah model pemenang dimuat ulang. Simpan pipeline di Drive, lalu commit ringkasan hasil dan entri logbook. Sesudah bukti itu tersedia, centang tuning SVM dan jadikan uji BERT satu batch sebagai tugas aktif.

## Mengulang persiapan data

Jalankan dari root repo pada PowerShell dengan Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/00_check_env.py --output artifacts/env_info.json
.\.venv\Scripts\python.exe scripts/01_prepare_data.py
```

Skrip membaca revisi dan checksum dari `data/raw/manifest.json`, mengunduh berkas asli yang belum tersedia, lalu memeriksa checksum sebelum memproses data. Di Colab, gunakan versi pustaka yang sama dan jalankan skrip dengan `--data-dir "/content/drive/MyDrive/Skripsi Banking77/data"` setelah Drive terpasang. ID baris dimulai dari 0 pada setiap CSV resmi. Daftar ID fitting dan validasi sama-sama merujuk ke `train.csv`.

Bandingkan `data/processed/split_indices.json` sesudah dua eksekusi. Ringkasan audit dan pasangan ID yang tumpang tindih antara train dan test tersedia di `data/processed/audit_report.json`.

## Baseline TF-IDF–SVM dan demo terminal

Untuk Colab, buka `Skripsi Banking77/notebooks/svm_baseline.ipynb` dari Google Drive dengan Google Colaboratory, gunakan runtime CPU, lalu jalankan semua sel. Notebook memakai salinan `03_train_svm.py`, `predict_cli.py`, dan `requirements.txt` di `notebooks/runner/` pada Drive. Sumber ketiganya ada di repo. Satu run membaca train resmi sesuai checksum dan ID split yang sudah diaudit, lalu menulis `models/svm_baseline_colab.joblib` dan `results/svm_baseline_colab.json` di Drive. Sel terakhir menampilkan label demo dan checksum model.

Sesudah berkas Colab tersinkron, jalankan dari root repo di laptop. Cocokkan checksum dan label terminal dengan keluaran sel terakhir di Colab.

```powershell
$modelColab = 'G:\My Drive\Skripsi Banking77\models\svm_baseline_colab.joblib'
Get-FileHash -Algorithm SHA256 -LiteralPath $modelColab
.\.venv\Scripts\python.exe scripts/predict_cli.py --model $modelColab 'When will my card arrive?'
```

Untuk mengulang pemeriksaan lokal dengan konfigurasi yang sama, gunakan perintah berikut. Hasilnya tersimpan di `artifacts/models/` dan `artifacts/results/`.

```powershell
.\.venv\Scripts\python.exe scripts/03_train_svm.py --output-dir artifacts --run-name local
```

## Tuning 12 konfigurasi TF-IDF–SVM

Buka **Google Drive → Skripsi Banking77 → notebooks → svm_tuning.ipynb** dengan Google Colaboratory. Gunakan runtime CPU, klik **Jalankan semua**, lalu pasang Drive akun proyek. Notebook menggunakan `04_tune_svm.py`, `svm_common.py`, dan `requirements.txt` dari `notebooks/runner/`. Jika memperbarui skrip baseline di Drive, sertakan juga `svm_common.py` di folder runner tersebut.

Skrip memakai train resmi, indeks fitting/validasi, urutan label resmi, serta laporan baseline untuk lingkungan yang dipilih. Hentikan pemeriksaan untuk menelusuri perubahan jika baris pembanding memberi macro-F1 yang berbeda dari baseline pada enam desimal. Sel terakhir memeriksa checksum keluaran dan menampilkan 12 konfigurasi, skor baseline, konfigurasi pemenang, dan jumlah prediksi yang cocok setelah model dimuat ulang.

Di Drive, buka `results/svm_tuning_colab.json` untuk ringkasan, `results/svm_tuning_colab.csv` untuk 12 skor, dan `results/svm_tuning_colab_predictions.csv` untuk prediksi pemenang per ID validasi. Model pemenang disimpan di `models/svm_tuned_colab.joblib`. Untuk mengulang di laptop, jalankan perintah berikut dari root repo dengan laporan baseline lokal di `artifacts/results/`.

```powershell
.\.venv\Scripts\python.exe scripts/04_tune_svm.py --output-dir artifacts --run-name local
```

## Uji BERT satu batch di Colab GPU

Di Google Drive, buka **Skripsi Banking77 → notebooks → bert_smoke.ipynb** dengan Google Colaboratory. Pilih **Runtime → Change runtime type → Python 3 → T4 GPU** (GPU lain juga bisa), simpan, lalu klik **Run all**. Saat diminta memasang Drive, gunakan akun proyek. Notebook memakai PyTorch bawaan runtime GPU, Transformers 4.57.6 serta skrip `05_bert_smoke.py` dan `svm_common.py` dari `notebooks/runner/`.

Skrip mencocokkan split dan pemetaan label terhadap laporan tuning SVM Colab. Sebanyak 16 pertanyaan fitting dipilih dengan seed 42 untuk satu langkah AdamW dengan learning rate 2e-5, weight decay 0,01, dan batas 128 token. Setelah memuat ulang model dan tokenizer dari checkpoint, skrip memeriksa token, pemetaan 77 label, logit, dan prediksi pada batch yang sama. Revisi sumber model dikunci agar eksperimen berikutnya dapat mengacu pada bobot awal yang sama. [Checkpoint sumber BERT](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)

Saat lulus, sel terakhir menampilkan **Uji BERT lulus** dan **Prediksi cocok 16/16**. Laporan terbaru ada di `results/bert_smoke_colab.json` dan menunjuk ke checkpoint uji di `models/bert_smoke_<id>/`. Setiap run yang berhasil menyimpan checkpoint tersendiri sekitar 440 MB. Angka 16/16 mengukur konsistensi setelah pemuatan ulang. Gunakan bobot BERT pralatih awal saat memulai eksperimen fine-tuning penuh.

## Fine-tuning BERT pada seed 42

Buka **Skripsi Banking77 → notebooks → bert_tuning.ipynb** di Google Colab. Pilih **Python 3 → T4 GPU**, klik **Save → Run all**, lalu hubungkan Drive akun proyek. Dua kandidat dilatih berurutan dari revisi bobot pralatih yang sama. Setiap kandidat memakai 8.003 pertanyaan fitting, batch 16, batas 128 token, AdamW dengan weight decay 0,01, dan learning rate konstan (2e-5 atau 5e-5). Notebook menampilkan kemajuan tiap 100 batch dan skor setelah evaluasi pada 2.000 pertanyaan validasi di akhir setiap epoch.

Pelatihan berakhir setelah maksimum lima epoch atau dua epoch berturut-turut tanpa perbaikan macro-F1. Skor terbaik yang seri dalam satu run memilih epoch lebih awal. Skor terbaik yang seri antar-run memilih learning rate lebih kecil. Runner memuat ulang checkpoint dan tokenizer pemenang tiap run serta membandingkan seluruh prediksi validasi.

Saat muncul **Tuning BERT selesai**, lihat `results/bert_tuning_seed42.json` untuk hasil kedua learning rate dan lokasi checkpoint terpilih. Setiap direktori kandidat di `models/` memuat `checkpoint/`, `report.json` (riwayat skor dan durasi tiap epoch, proporsi teks terpotong, konfigurasi, lingkungan, dan checksum), serta `validation_predictions.csv` dengan ID baris train resmi. Dua checkpoint memerlukan sekitar 880 MB di Drive.

Jika sesi terputus, jalankan semua sel kembali dari satu sesi GPU. Kandidat yang sudah selesai diverifikasi dan digunakan kembali. Kandidat yang masih dilatih mengulang dari epoch pertama. Tunggu ringkasan kedua run sebelum memilih learning rate untuk seed 13 dan 2026.

## Pengulangan BERT pada seed 13 dan 2026

Buka **Skripsi Banking77 → notebooks → bert_seeds.ipynb** dan jalankan semua sel pada GPU, sebaiknya T4 seperti kedua run seleksi. Notebook membaca `results/bert_tuning_seed42.json` dan memeriksa identitas serta checksum checkpoint pemenang. Seed 42 memakai hasil yang sudah tersimpan. Seed 13 dan 2026 masing-masing memulai pelatihan dari bobot pralatih awal dengan learning rate pemenang, indeks fitting/validasi yang sama, dan aturan pemilihan epoch yang sama.

Tunggu hingga muncul **Pengulangan BERT selesai**. Ringkasan `results/bert_seeds_validation.json` memuat skor validasi, epoch terpilih, serta lokasi artefak tiap seed, rata-rata ketiga skor, dan simpangan baku sampel. Setiap run tambahan menyimpan checkpoint sekitar 440 MB. Jika Colab terputus, ulangi **Run all**. Run tambahan yang sudah selesai akan digunakan kembali setelah pemeriksaan checksum.

## Pemeriksaan seed SVM dan benchmark validasi CPU

Gunakan laptop yang sama untuk kedua model. Dari folder Drive proyek, salin `models/svm_tuned_colab.joblib` dan folder pemenang `models/bert_seed42_lr5e-05/` ke `artifacts/models/` di repo. Folder BERT menyertakan checkpoint serta CSV prediksi validasi. Salin juga `results/svm_tuning_colab_predictions.csv` ke `artifacts/results/`. Siapkan data dengan skrip persiapan bila train resmi belum tersedia lokal.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe scripts/07_check_svm_seeds.py
.\.venv\Scripts\python.exe scripts/08_benchmark_validation.py
```

Skrip pertama memeriksa pilihan solver LinearSVC pada dimensi matriks fitting dan menghasilkan `artifacts/results/svm_seeds_validation.json`. Skrip kedua memverifikasi checksum artefak seed 42 dan prediksi acuan. Setelah 100 permintaan pemanasan per pipeline, kedua model memprediksi seluruh 2.000 teks validasi satu per satu dalam tiga putaran dengan urutan ID berpasangan. Setiap putaran memakai blok model terpisah dan posisi blok pertama bergantian. Timer mengukur praproses hingga label keluar. Identitas perangkat, thread efektif, ukuran artefak, median, dan p95 tercatat di `artifacts/validation_cpu/benchmark.json`. Observasi per ID ada di `observations.csv`. Keputusan model untuk FastAPI ada di `model_selection.json` pada folder yang sama.

Gunakan `--output` dengan direktori baru saat mengulang benchmark, misalnya `--output artifacts/validation_cpu_repeat`. Hasil pembekuan yang dipakai untuk skripsi merujuk ke pengukuran yang ditautkan di logbook.

## Audit kemiripan train–test dan evaluasi test resmi

Jalankan audit kemiripan **sebelum** evaluasi test agar daftar ID pengecualian untuk analisis sensitivitas sudah tetap sebelum skor test terlihat. Skrip hanya memerlukan `train.csv` dan `test.csv` dari skrip persiapan.

```powershell
.\.venv\Scripts\python.exe scripts/09_audit_near_duplicates.py
```

Teks diseragamkan spasinya, diubah dengan casefold, lalu deret `\w+` dijadikan himpunan token. Pasangan train–test dengan indeks Jaccard minimal 0,90 yang tidak identik setelah penyeragaman spasi ditandai sebagai hampir identik. Hasilnya, termasuk daftar pasangan dan tiga subset test (resmi, tanpa teks identik, tanpa teks identik atau hampir identik), tersimpan di `data/processed/near_duplicate_report.json`.

Untuk evaluasi akhir, salin dari Drive ke `artifacts/models/` pipeline `models/svm_tuned_colab.joblib` serta folder `models/bert_seed42_lr5e-05/`, `models/bert_seed13_lr5e-05/`, dan `models/bert_seed2026_lr5e-05/`. Laporan per seed sudah ada di `artifacts/results/`. Lalu jalankan dari root repo di laptop dengan lingkungan `requirements-cpu.txt`.

```powershell
.\.venv\Scripts\python.exe scripts/10_evaluate_test.py
```

Skrip memeriksa checksum test, pemetaan label, pipeline SVM, dan keenam berkas tiap checkpoint, serta memastikan BERT seed 42 adalah artefak yang dibekukan di `model_selection.json`. Keluaran di `artifacts/test_eval/`:

| Berkas | Isi |
|---|---|
| `test_report.json` | Accuracy, macro-precision, macro-recall, dan macro-F1 tiap model pada tiga subset; rata-rata dan simpangan baku BERT tiga seed; interval persentil 95% selisih macro-F1 BERT − SVM seed 42 dari 2.000 bootstrap berpasangan berstrata kelas (seed 2026); 10 pasangan intent paling sering tertukar per model beserta contoh teks; identitas artefak |
| `per_class.csv` | Precision, recall, F1, dan support 77 intent untuk SVM dan BERT seed 42 (bahan lampiran) |
| `confusion_svm_s42.csv`, `confusion_bert_s42.csv` | Confusion matrix 77 × 77 |
| `predictions.csv` | Prediksi keempat model per ID test. Berkas ini disimpan di Drive `results/test_eval/`, checksum-nya dicatat di laporan |

Evaluasi BERT memakai batch 32 tanpa gradien di CPU, sekitar beberapa menit per seed. Waktu inferensi pada test diukur terpisah dengan benchmark satu input.

## Latency satu input pada test resmi

Jalankan setelah evaluasi test selesai, di laptop dan lingkungan yang sama dengan benchmark validasi. Tutup aplikasi berat dan gunakan charger agar CPU tidak diturunkan kecepatannya.

```powershell
.\.venv\Scripts\python.exe scripts/11_benchmark_test.py
```

Prosedurnya sama dengan Bab 3.4.2: satu thread, batch 1, 100 pemanasan dari fitting, lalu tiga putaran atas 3.080 pertanyaan test dengan seed urutan 2026, 2027, dan 2028. Urutan blok model bergantian tiap putaran. Setiap label dicocokkan dengan `artifacts/test_eval/predictions.csv`, dan skrip berhenti bila ada yang berbeda. Ringkasan median, p95 per putaran, median dari tiga median, ukuran artefak, dan lingkungan tersimpan di `artifacts/test_cpu/benchmark.json`. Observasi per ID ada di `observations.csv`, yang disimpan di Drive `results/test_cpu/`. Durasinya sekitar 40–60 menit karena BERT memproses 9.240 permintaan.

## Backend FastAPI dan riwayat SQLite

Backend memuat model yang dibekukan di `artifacts/validation_cpu/model_selection.json`, yaitu `bert-s42-0c271660418c`, satu kali saat server mulai. Sebelum dipakai, checksum keenam berkas checkpoint dicocokkan dengan keputusan itu. Prediksi memakai fungsi `scripts/inference.py` yang sama dengan benchmark. Siapkan `artifacts/models/bert_seed42_lr5e-05/checkpoint/` seperti pada bagian evaluasi test.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
cd backend
..\.venv\Scripts\python.exe -m pytest -q
..\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --port 8000
```

Buka `http://127.0.0.1:8000/docs` untuk mencoba endpoint dari browser.

| Endpoint | Fungsi |
|---|---|
| `GET /health` | `ready` beserta versi model, atau HTTP 503 `not_ready` beserta alasan bila artefak tidak ada atau checksum berbeda |
| `POST /api/v1/classify` | Body `{"text": "..."}` dengan panjang 1–2.000 karakter setelah spasi di tepi dihapus. Mengembalikan `prediction_id`, `intent`, `model_version`, dan `pipeline_latency_ms` (waktu prediksi model saja), lalu menyimpan satu baris riwayat. Input tidak valid ditolak dengan HTTP 422 dan tidak disimpan. Bila model belum siap, responsnya HTTP 503 |
| `GET /api/v1/predictions?limit=20&offset=0` | Riwayat terbaru lebih dulu, `limit` 1–100 |
| `GET /api/v1/model/metrics` | Keputusan model, benchmark validasi, evaluasi test, dan benchmark test. Bagian yang berkasnya belum ada bernilai `null` |

Riwayat tersimpan di `backend/data/predictions.db` dan tidak masuk Git. Tes otomatis di `backend/tests/` memakai prediktor tiruan, sehingga dapat dijalankan tanpa checkpoint. Tes ini mencakup skenario Tabel 3.4 yang tidak bergantung pada model: input kosong, batas 2.000/2.001 karakter, karakter khusus, input non-Inggris dan luar domain, model belum siap, paginasi riwayat, riwayat setelah server dimulai ulang, dan halaman metrik. Uvicorn berjalan dengan satu worker. PyTorch memakai jumlah thread bawaan, yang dicatat saat mengukur latency API.

## Frontend Next.js dan uji integrasi

Pasang Node.js LTS (versi 20 atau lebih baru), lalu jalankan backend seperti pada bagian sebelumnya. Di terminal kedua:

```powershell
cd frontend
npm install
npm run build
npm run start
```

Buka `http://localhost:3000`. Frontend memanggil backend di `http://127.0.0.1:8000`. Jika port backend berbeda, atur alamatnya lewat `NEXT_PUBLIC_API_BASE` sebelum `npm run build`.

| Halaman | Isi |
|---|---|
| **Klasifikasi** (`/`) | Petunjuk input bahasa Inggris, kotak teks dengan penghitung 2.000 karakter, tombol Klasifikasikan, contoh pertanyaan, serta hasil berupa intent, versi model, waktu prediksi, dan ID riwayat. Pesan galat ditampilkan bila backend mati atau model belum siap |
| **Riwayat** (`/riwayat`) | 10 prediksi per halaman, terbaru lebih dulu, dari SQLite melalui API |
| **Evaluasi** (`/evaluasi`) | Keputusan validasi, kualitas test kedua model, bootstrap, BERT tiga seed, subset sensitivitas, dan latency validasi serta test, semuanya dibaca dari `GET /api/v1/model/metrics` |

Sesudah backend dan frontend berjalan, lakukan uji konsistensi label API dan prediksi offline (Bab 3.6) dari root repo:

```powershell
.\.venv\Scripts\python.exe scripts/12_test_api_parity.py
```

Skrip memastikan backend melayani model yang dibekukan, lalu memilih 100 pertanyaan test dengan seed 2026: satu dari setiap intent dan 23 tambahan. Setiap teks dikirim berurutan ke `POST /api/v1/classify`, dan labelnya dicocokkan dengan kolom `bert_s42` pada `artifacts/test_eval/predictions.csv`. Kriteria lulusnya 100/100. Waktu respons API (pulang-pergi localhost) dicatat terpisah dari waktu prediksi model. Hasilnya ada di `artifacts/api_parity/parity.json` dan `parity.csv`. Ke-100 permintaan juga masuk ke riwayat.

Hasil 25 Desember 2026: **100/100 cocok**. Median respons API 67,1 ms dan p95 87,8 ms; median waktu prediksi di backend 51,7 ms. Backend memakai thread PyTorch bawaan, jadi angka ini bukan pengganti benchmark satu thread.
