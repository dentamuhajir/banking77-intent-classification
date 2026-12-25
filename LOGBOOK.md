# Log penelitian Banking77

## 18 November 2026 · Setup minggu pertama

Repo GitHub proyek berhasil dikloning dalam keadaan kosong. Kode eksperimen Python, FastAPI, dan Next.js akan berbagi satu repo. Aturan commit dan pencatatan tersedia di `AGENTS.md`.

Protokol di `docs/audit-data.md` menetapkan pemeriksaan data sebelum pelatihan. Pemisahan berbasis kelompok teks mengurangi risiko pertanyaan identik tersebar pada fitting dan validasi.

## 18 November 2026 · Audit data dan pembagian untuk kedua model

Revisi PolyAI `57ec275d8078af65b7731c2a98be812d844a6d6b` menghasilkan 10.003 baris train dan 3.080 baris test dengan 77 intent. Semua teks dan label terisi. Semua label ada dalam daftar resmi. Audit setelah trim dan penyeragaman spasi menemukan empat kelompok duplikat di train, satu di test, serta tujuh pertanyaan unik yang muncul di kedua subset resmi. Label pada seluruh kelompok konsisten. Semua baris dipertahankan. Tujuh pasangan train–test tercatat di laporan untuk pembahasan evaluasi akhir.

Pembagian berstrata pada kelompok teks unik dengan seed 42 menghasilkan 8.003 baris fitting dan 2.000 validasi. Setiap subset mencakup 77 kelas. Pemeriksaan terhadap CSV dan indeks mengonfirmasi cakupan 10.003 ID train serta irisan ID dan teks kosong antarsubset. Dua eksekusi menghasilkan SHA-256 indeks yang sama, `609612f252faf7af963e08178b449d046d93ea0c03dedf4c30136ee2d01d28f0`.

Bukti tersimpan di `data/raw/manifest.json`, `data/processed/audit_report.json`, `data/processed/label_mapping.json`, dan `data/processed/split_indices.json`. Lingkungan lokal menggunakan Python 3.11.0 dan scikit-learn 1.6.1. Hasil pemeriksaan perangkat dan pustaka tersedia di `artifacts/env_info.json`.

## 24 November 2026 · Baseline TF-IDF–SVM di laptop

Satu konfigurasi awal memakai unigram, min_df 1, C 1, dan seed 42 untuk memeriksa alur pelatihan sampai prediksi dari disk. Skrip membaca train resmi dan indeks split 18 November. TF-IDF dan LinearSVC di-fit pada 8.003 pertanyaan. Macro-F1 pada 2.000 pertanyaan validasi dari 77 intent adalah **0,882217**. LinearSVC konvergen dalam 13 iterasi. Semua 2.000 prediksi identik setelah pipeline dimuat ulang.

Dalam proses terminal terpisah, model lokal dan salinannya di Drive sama-sama memprediksi `card_delivery_estimate` untuk “When will my card arrive?”. Model ada di Drive `Skripsi Banking77/models/svm_baseline_local.joblib`. Laporan ada di Drive `results/svm_baseline_local.json` dan di repo pada `artifacts/results/svm_baseline_local.json`. Checksum salinan model dan laporan pada Drive untuk desktop cocok dengan sumber lokal.

Kode, notebook, dan laporan lokal tersimpan dalam commit `0cc891e`. Test resmi belum dievaluasi.

### Verifikasi demo Colab dan laptop

Checklist demo diselesaikan pada 24 November 2026.

- [x] Di Google Drive, buka `Skripsi Banking77 → notebooks → svm_baseline.ipynb` dengan Google Colaboratory. Pilih runtime **CPU**, klik **Jalankan semua**, lalu hubungkan akun Drive yang menyimpan folder proyek ketika diminta.
- [x] Setelah sel terakhir selesai, catat label untuk “When will my card arrive?” dan SHA-256 yang ditampilkan. Pastikan model `models/svm_baseline_colab.joblib` dan laporan `results/svm_baseline_colab.json` tersedia di folder Drive proyek.
- [x] Setelah model tersinkron ke laptop, jalankan perintah PowerShell di [panduan demo terminal](README.md#baseline-tf-idfsvm-dan-demo-terminal). Bandingkan SHA-256 berkas dan label terminal dengan keluaran sel terakhir Colab untuk pertanyaan yang sama.
- [x] Tambahkan entri logbook bertanggal yang memuat macro-F1 validasi Colab, lokasi laporan, hasil pemeriksaan checksum, serta kedua label aktual. Jika checksum dan label cocok, tandai demo terminal selesai di Roadmap Coding Banking77 dan lanjutkan ke tuning 12 konfigurasi SVM.

## 24 November 2026 · Hasil verifikasi model Colab di laptop

Colab melatih baseline pada 8.003 baris fitting menggunakan indeks seed 42 yang sama dengan repo. Macro-F1 pada 2.000 baris validasi adalah **0,882217**. Seluruh 2.000 prediksi validasi tetap sama setelah model dimuat ulang di Colab. Model ada di Drive pada `Skripsi Banking77/models/svm_baseline_colab.joblib`. Laporan `results/svm_baseline_colab.json` di Drive dan [salinannya di repo](artifacts/results/svm_baseline_colab.json) memiliki checksum yang sama.

Di laptop, SHA-256 model dari Drive cocok dengan keluaran sel terakhir Colab dan laporan JSON, yaitu `4e7f6f8288e91b1412f5474199e7d82c8e146f73e32f3279d748e40ab9c64bc0`. Untuk “When will my card arrive?”, Colab menghasilkan `card_delivery_estimate` dan terminal laptop menghasilkan `card_delivery_estimate` saat memuat model tersebut. Target demo SVM di terminal selesai. Langkah berikutnya adalah tuning 12 konfigurasi SVM pada split validasi yang sama.

## 13 Desember 2026 · Tuning SVM lokal dan persiapan Colab

Seluruh 12 konfigurasi konvergen pada split seed 42 dengan 8.003 pertanyaan fitting dan 2.000 validasi. Konfigurasi unigram baseline kembali menghasilkan macro-F1 0,882217. Unigram–bigram dengan min_df 1 dan C 1 menempati peringkat pertama dengan macro-F1 0,886044, kosakata 20.887 fitur, dan 42 iterasi. Seluruh 2.000 prediksi pemenang cocok setelah model dimuat ulang. Perhitungan ulang macro-F1 dari prediksi per ID menghasilkan skor yang sama. [Tabel 12 konfigurasi](artifacts/results/svm_tuning_local.csv) · [Ringkasan dan checksum](artifacts/results/svm_tuning_local.json)

Model lokal tersimpan di Drive pada `Skripsi Banking77/models/svm_tuned_local.joblib` dengan SHA-256 `fc3463a86c75b1c5e3488170def6dc13b903276ab5cb12a33d4e600e312a2100`. Folder `results/` memuat tabel, ringkasan, dan prediksi validasi lokal. Salinan notebook tuning, runner, dan hasil lokal di Drive telah diperiksa dengan SHA-256. Langkah berikutnya adalah menjalankan `notebooks/svm_tuning.ipynb` di Colab CPU dan mencatat hasil Colab sebelum uji BERT satu batch.

## 13 Desember 2026 · Verifikasi tuning SVM Colab

Colab menyelesaikan 12 konfigurasi pada split seed 42. Seluruh konfigurasi konvergen. Unigram–bigram dengan min_df 1 dan C 1 memperoleh macro-F1 validasi tertinggi, 0,886044, dibandingkan baseline 0,882217. Perhitungan ulang dari prediksi per ID menghasilkan skor yang sama. Untuk konfigurasi terpilih, seluruh 2.000 label prediksi Colab identik dengan prediksi laptop dan tetap sama saat pipeline dimuat ulang di Colab. [Hasil 12 konfigurasi](artifacts/results/svm_tuning_colab.csv) · [Ringkasan Colab](artifacts/results/svm_tuning_colab.json)

Sebelas dari 12 konfigurasi menghasilkan macro-F1 identik di kedua lingkungan. Untuk unigram, min_df 2, C 10, skor Colab 0,857041 dan skor lokal 0,857073. Konfigurasi pemenang tetap sama. SHA-256 model Drive `Skripsi Banking77/models/svm_tuned_colab.joblib` cocok dengan laporan, yaitu `9b8c82e1b945f2252893b21c409089596e80f2e53c3c148aa5fba142f704d6e2`. Terminal laptop yang memuat model ini menghasilkan `card_delivery_estimate` untuk “When will my card arrive?”. Tahap berikutnya adalah uji BERT satu batch pada GPU menggunakan split dan pemetaan label yang sama.

## 13 Desember 2026 · Persiapan uji BERT satu batch

Notebook dan runner tersedia di Drive. Pada pemeriksaan lokal, 16 ID yang dipilih dengan seed 42 seluruhnya berada di fitting, teks serta targetnya cocok dengan train resmi, dan urutan 77 label cocok dengan laporan SVM. Pemeriksaan juga menolak checksum pemetaan yang berbeda. Salinan notebook, runner, dan masukan di Drive telah dicocokkan dengan repo. Uji satu langkah AdamW dan pemuatan ulang checkpoint menunggu eksekusi GPU Colab. [Panduan menjalankan notebook](README.md#uji-bert-satu-batch-di-colab-gpu)

## 13 Desember 2026 · Hasil uji BERT satu batch

Colab menyelesaikan satu langkah AdamW pada Tesla T4 dengan batch 16, seed 42, learning rate 2e-5, weight decay 0,01, dan batas 128 token. Loss batch adalah 4,433208. Setelah model dan tokenizer dimuat ulang di Colab, seluruh 16 label prediksi tetap sama. Nilai 16/16 mengukur konsistensi pemuatan ulang pada batch fitting. Pemeriksaan di laptop mengonfirmasi bahwa ID sampel, target untuk setiap ID, checksum split, dan pemetaan 77 label sesuai data eksperimen SVM. [Laporan Colab dan identitas checkpoint](artifacts/results/bert_smoke_colab.json)

Keenam berkas checkpoint di Drive cocok dengan SHA-256 dalam laporan. Berkas bobot `model.safetensors` memiliki SHA-256 `46d86f56630d9525394e7a3d1c77d53821f7fd2d795d982bd6acf30b2079e4c6`. Pemetaan dua arah pada konfigurasi checkpoint juga cocok dengan 77 label resmi. Tahap berikutnya adalah menyiapkan dua run fine-tuning dari bobot pralatih awal dengan learning rate 2e-5 dan 5e-5 pada seed 42.

## 13 Desember 2026 · Persiapan fine-tuning BERT seed 42

Notebook `bert_tuning.ipynb` dan runner `06_tune_bert.py` siap di Drive. Setiap learning rate memakai nilai konstan dan memulai pelatihan dari revisi BERT pralatih yang sama. Uji teknis pada CPU menggunakan BERT kecil dengan bobot awal acak serta split 8.003/2.000 yang diaudit. Uji ini memeriksa batas pemotongan token, kedua learning rate, penghentian dini, pemilihan saat skor seri, macro-F1 dari prediksi per ID, dan pemuatan ulang checkpoint. Simulasi putus sebelum kandidat kedua menunjukkan kandidat pertama yang selesai dapat digunakan kembali. Perubahan berkas prediksi kandidat terdeteksi saat verifikasi checksum.

Eksperimen utama menunggu eksekusi di Colab GPU. Sumber hasilnya adalah `results/bert_tuning_seed42.json` di Drive serta laporan per kandidat yang ditunjuk berkas tersebut. [Panduan Colab](README.md#fine-tuning-bert-pada-seed-42)

## 13 Desember 2026 · Hasil seleksi BERT pada seed 42

Kedua run menyelesaikan lima epoch pada Tesla T4. Learning rate 2e-5 mencapai macro-F1 validasi 0,915570 dan learning rate 5e-5 mencapai 0,920340, masing-masing pada epoch 5. Skor keduanya terkonfirmasi dari prediksi per ID pada 2.000 baris validasi. Label acuan cocok dengan train resmi. Laporan Colab mencatat 2.000/2.000 prediksi cocok setelah pemuatan ulang untuk kedua run. Pada batas 128 token, jumlah pertanyaan terpotong adalah nol pada fitting dan validasi. [Ringkasan seleksi](artifacts/results/bert_tuning_seed42.json) · [Run 2e-5](artifacts/results/bert_seed42_lr2e-05_report.json) · [Run 5e-5](artifacts/results/bert_seed42_lr5e-05_report.json)

Learning rate 5e-5 dipilih untuk seed 13 dan 2026. Selisih macro-F1 validasi BERT seed 42 terhadap SVM terpilih ialah +0,034296. Keenam berkas checkpoint pemenang di Drive cocok dengan SHA-256 laporan. SHA-256 bobot `models/bert_seed42_lr5e-05/checkpoint/model.safetensors` adalah `0c271660418c0e16dbf274e5fb6eb8bb2a332de1610d35049db399af091fcef6`. Kedua eksperimen ini menggunakan data fitting dan validasi.

Notebook `bert_seeds.ipynb` siap di Drive untuk dua run tambahan dari bobot pralatih awal. Uji teknis pada CPU dengan BERT kecil memeriksa pemisahan seed pelatihan dan seed split, penggunaan kembali run 42, pemulihan setelah interupsi, serta perhitungan rata-rata dan simpangan baku sampel dari tiga skor. Salinan notebook dan runner di Drive cocok dengan repo. [Petunjuk Colab](README.md#pengulangan-bert-pada-seed-13-dan-2026)

## 13 Desember 2026 · Validasi BERT pada tiga seed untuk Bab 4

Ketiga run menggunakan learning rate 5e-5 pada Tesla T4, dengan 8.003 pertanyaan fitting dan 2.000 pertanyaan validasi yang sama. Seed pelatihan berubah, sedangkan seed split tetap 42. Run seed 42 menggunakan kembali checkpoint pemenang seleksi learning rate. Epoch terpilih adalah epoch dengan macro-F1 validasi tertinggi pada masing-masing run.

| Seed pelatihan | Epoch terpilih | Macro-F1 validasi |
|---:|---:|---:|
| 13 | 4 | 0,913146 |
| 42 | 5 | 0,920340 |
| 2026 | 4 | 0,914502 |

Rata-rata macro-F1 validasi adalah **0,915996** dengan **simpangan baku sampel 0,003823** (tiga seed, pembagi n−1). Perhitungan menggunakan skor sebelum pembulatan. Untuk setiap run, ID dan label acuan cocok dengan split yang diaudit. Menghitung ulang macro-F1 dari 2.000 prediksi per ID menghasilkan skor yang sama dengan laporan. Colab mencatat 2.000/2.000 prediksi identik setelah checkpoint dimuat ulang pada masing-masing seed. [Ringkasan tiga seed](artifacts/results/bert_seeds_validation.json) · [Seed 13](artifacts/results/bert_seed13_lr5e-05_report.json) · [Seed 42](artifacts/results/bert_seed42_lr5e-05_report.json) · [Seed 2026](artifacts/results/bert_seed2026_lr5e-05_report.json)

Untuk pemilihan model prototipe, perbandingan yang ditetapkan menggunakan artefak seed 42. BERT memperoleh 0,920340 dan SVM memperoleh 0,886044 pada validasi, dengan selisih +0,034296. Sesuai ambang 0,005, BERT memenuhi kriteria kualitas. Tahap berikutnya adalah pemeriksaan solver SVM untuk pengulangan seed sesuai Bab 3, benchmark inferensi kedua artefak pada CPU laptop, dan pencatatan keputusan sebelum evaluasi test resmi.

## 13 Desember 2026 · Pemeriksaan seed LinearSVC

Pada matriks fitting dengan 8.003 baris dan 20.887 fitur, scikit-learn 1.6.1 memilih solver dual untuk konfigurasi LinearSVC terpilih. Pemeriksaan lokal pada seed 13 dan 2026 menggunakan split dan parameter yang sama dengan seed 42. Keduanya konvergen dalam 41 iterasi, dibandingkan dengan 42 iterasi pada run acuan. Semua 2.000 prediksi identik dengan acuan untuk kedua seed tambahan. Macro-F1 validasi tiga seed adalah 0,886044 dengan simpangan baku sampel 0. [Laporan seed SVM dan checksum](artifacts/results/svm_seeds_validation.json)

## 13 Desember 2026 · Latency validasi dan pembekuan model prototipe

Laptop AMD Ryzen 5 6600H menjalankan kedua model seed 42 pada CPU dengan satu thread, batch 1, dan 100 permintaan pemanasan per pipeline dari fitting. Tiga putaran memproses 2.000 pertanyaan validasi dalam urutan ID yang sama bagi kedua model. Timer mencakup pemrosesan teks sampai label. Seluruh 12.000 label hasil pengukuran cocok dengan prediksi acuan masing-masing. Median dan p95 berikut dihitung ulang dari catatan per ID.

| Seed urutan | Median SVM (ms) | p95 SVM (ms) | Median BERT (ms) | p95 BERT (ms) |
|---:|---:|---:|---:|---:|
| 2026 | 1,314 | 2,061 | 108,007 | 189,254 |
| 2027 | 1,109 | 1,947 | 117,442 | 204,338 |
| 2028 | 1,424 | 2,544 | 120,345 | 206,691 |

Median dari tiga median putaran adalah **1,314 ms untuk SVM** dan **117,442 ms untuk BERT** pada laptop ini. Selisih macro-F1 validasi seed 42 sebesar **+0,034296** untuk BERT melampaui toleransi 0,005. Sesuai aturan Bab 3, model prototipe dibekukan sebagai **bert-s42-0c271660418c**, checkpoint BERT epoch 5 dengan learning rate 5e-5. Evaluasi performa pada test resmi dijadwalkan setelah keputusan ini. Versi pustaka, ukuran model, dan ukuran tiap putaran tersedia di laporan. Observasi per pertanyaan tersimpan di Drive pada `Skripsi Banking77/results/validation_cpu/observations.csv`. [Benchmark CPU](artifacts/validation_cpu/benchmark.json) · [Keputusan dan identitas artefak](artifacts/validation_cpu/model_selection.json)

## 19 Desember 2026 · Reproduksi audit kemiripan train–test sebelum evaluasi test

Bab 3.2.2 draf 13 Desember menyebut 129 pasangan hampir identik, tetapi repo belum memuat skrip atau daftar ID-nya. `scripts/09_audit_near_duplicates.py` mereproduksi angka tersebut dari revisi PolyAI yang sama: setelah penyeragaman spasi dan casefold, himpunan token `\w+` dengan Jaccard ≥ 0,90 dan teks tidak identik menghasilkan **129 pasangan**, **116 baris test unik**, 124 baris train unik, dan **4 pasangan dengan label berbeda**. Angka ini cocok dengan naskah.

Subset sensitivitas ditetapkan sebelum skor test dilihat: test resmi 3.080 baris, tanpa teks identik 3.073 baris, dan tanpa teks identik atau hampir identik 2.959 baris. Subset terakhir tetap memuat 77 kelas dengan 34–40 pertanyaan per kelas. Empat pasangan berbeda label, misalnya “Is my transfer pending?” (`pending_transfer`) dan “My transfer is pending.” (`balance_not_updated_after_bank_transfer`), dapat dibahas di Bab 4 sebagai contoh batas label yang berdekatan. [Laporan kemiripan](data/processed/near_duplicate_report.json)

Skrip evaluasi test `scripts/10_evaluate_test.py` disiapkan untuk dijalankan di laptop dengan artefak dari Drive. Alur metrik, bootstrap, confusion matrix, dan pasangan tertukar sudah diuji dengan pipeline SVM yang dilatih ulang dan prediksi BERT tiruan. Hasil resmi menunggu eksekusi dengan checkpoint asli.

## 19 Desember 2026 · Evaluasi test resmi kedua model

Evaluasi dijalankan di laptop (Windows, Python 3.11.0, PyTorch 2.6.0, Transformers 4.57.6, scikit-learn 1.6.1) setelah model dibekukan pada 13 Desember sebagai `bert-s42-0c271660418c`. Audit kemiripan diulang di laptop dan hasilnya sama: 129 pasangan, 116 baris test, dan 4 pasangan beda label. Seluruh checksum test, pemetaan label, pipeline SVM, dan keempat checkpoint cocok dengan laporan. Tidak ada teks test yang terpotong pada batas 128 token.

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF–SVM seed 42 | 0,883117 | 0,887004 | 0,883117 | **0,883220** |
| BERT seed 42 (model web) | 0,916883 | 0,921627 | 0,916883 | **0,916911** |
| BERT seed 13 | 0,916558 | 0,920357 | 0,916558 | 0,916514 |
| BERT seed 2026 | 0,917208 | 0,922189 | 0,917208 | 0,916995 |

Selisih macro-F1 BERT − SVM pada seed 42 adalah **+0,033692**. Interval persentil 95% dari 2.000 bootstrap berpasangan berstrata kelas (seed 2026) adalah **[+0,023650; +0,044547]**, dan seluruh replikasi bernilai positif. Interval tidak mencakup nol, sehingga hasil ini mendukung arah H1. Macro-F1 test BERT tiga seed rata-rata 0,916807 dengan simpangan baku sampel 0,000257, lebih sempit dibanding validasi (0,003823).

Analisis sensitivitas tidak mengubah urutan model. Tanpa 7 teks identik (3.073 baris), macro-F1 SVM 0,882939 dan BERT s42 0,916744. Tanpa teks identik maupun hampir identik (2.959 baris), macro-F1 SVM 0,879503 dan BERT s42 0,913846. Selisihnya tetap sekitar 0,034.

Per kelas, BERT lebih tinggi pada 60 intent, lebih rendah pada 14, dan sama pada 3. F1 terendah SVM ada pada `top_up_failed` (0,725) dan `pending_transfer` (0,727). F1 terendah BERT ada pada `pending_transfer` (0,771) dan `top_up_failed` (0,795). Penurunan terbesar BERT terhadap SVM terjadi pada `reverted_card_payment?` (−0,114). Pasangan yang paling sering tertukar pada BERT adalah `card_arrival`–`card_delivery_estimate` (10 kasus, 5 per arah), yaitu contoh latar belakang Bab 1. Pada SVM, pasangan teratas adalah `unable_to_verify_identity`–`verify_my_identity` (9 kasus). Pasangan `top_up_failed`–`top_up_reverted` dan transfer (`pending_transfer`, `balance_not_updated_after_bank_transfer`, `transfer_not_received_by_recipient`, `transfer_timing`) sering tertukar pada kedua model.

Ringkasan, metrik per kelas, dan confusion matrix tersimpan di repo pada `artifacts/test_eval/`. `predictions.csv` (SHA-256 `2cdaa6b47a195c1d40477e386fcff4c00e90508cc0c4ae39c36ddd2f0491d563`) disimpan di Drive `results/test_eval/`. [Laporan test](artifacts/test_eval/test_report.json) · [Per kelas](artifacts/test_eval/per_class.csv)

## 19 Desember 2026 · Latency satu input pada test resmi

Benchmark dijalankan di laptop yang sama (AMD Ryzen 5 6600H) dengan prosedur Bab 3.4.2: satu thread, batch 1, 100 pemanasan dari fitting, dan tiga putaran atas 3.080 pertanyaan test. Seluruh 18.480 label hasil pengukuran cocok dengan prediksi evaluasi test. Durasinya 16 menit (18.25–18.41 WIB).

| Seed urutan | Median SVM (ms) | p95 SVM (ms) | Median BERT (ms) | p95 BERT (ms) |
|---:|---:|---:|---:|---:|
| 2026 | 0,868 | 1,318 | 108,474 | 172,660 |
| 2027 | 0,722 | 0,841 | 89,173 | 133,033 |
| 2028 | 0,717 | 0,807 | 89,178 | 133,016 |

Median dari tiga median adalah **0,722 ms untuk SVM** dan **89,178 ms untuk BERT**. Median BERT sekitar 124 kali median SVM, sehingga hasil ini mendukung arah H2. Ukuran artefak SVM 3,2 MB dan checkpoint BERT 439,1 MB. Putaran pertama kedua model lebih lambat dibanding dua putaran berikutnya, dan pola serupa terlihat pada validasi. Karena itu, ringkasan memakai median antarputaran. Kedua model juga lebih cepat dibanding pengukuran validasi 13 Desember (SVM 1,314 ms, BERT 117,442 ms). Perbedaan ini kemungkinan dipengaruhi kondisi daya dan beban laptop, sehingga angka absolut perlu dibaca bersama lingkungan pengukurannya. Urutan dan besaran relatif kedua model tetap sama.

[Benchmark test](artifacts/test_cpu/benchmark.json). Observasi per ID (SHA-256 `fcae912032c669787bdcec80ec7b39dd60ae63df214518e1aa4d26696f3ddfcf`) tersimpan di `artifacts/test_cpu/observations.csv` di laptop. Salin ke Drive `results/test_cpu/`.

## 25 Desember 2026 · Uji integrasi API dan prototipe web

Backend FastAPI dan frontend Next.js dijalankan di laptop yang sama dengan model `bert-s42-0c271660418c`. `/health` melaporkan status `ready`, dan ketiga halaman (Klasifikasi, Riwayat, Evaluasi) tampil dengan data dari API. Uji coba manual memakai tiga pertanyaan. Permintaan pertama butuh 651,5 ms karena masih tahap pemanasan, sedangkan dua permintaan berikutnya sekitar 80 ms. “When will my card arrive?” diberi label `card_delivery_estimate`. Pasangan ini memang paling sering tertukar pada BERT di data test.

`scripts/12_test_api_parity.py` mengirim 100 pertanyaan test (seed 2026, mencakup 77 intent) secara berurutan ke `POST /api/v1/classify`. **Ke-100 label API sama dengan prediksi offline** kolom `bert_s42` di `predictions.csv` (SHA-256 `2cdaa6b4…1d563`), sehingga kriteria parity 100/100 terpenuhi. Sebanyak 97 dari 100 label juga sesuai dengan label asli. Tiga kesalahannya identik dengan prediksi offline, yaitu ID 1324, 1381, dan 1055.

| Ukuran | Median (ms) | p95 (ms) |
|---|---:|---:|
| Respons API pulang-pergi localhost (validasi, prediksi, serialisasi, SQLite) | 67,106 | 87,840 |
| Waktu prediksi di dalam backend | 51,679 | – |

Angka latency ini menggambarkan pengalaman pengguna prototipe dan tidak menggantikan benchmark Bab 3.4.2. Backend tidak membatasi PyTorch ke satu thread, sehingga waktu prediksinya lebih cepat dibanding benchmark satu thread (BERT 89,178 ms). Selisih respons API dengan waktu prediksi, sekitar 15 ms, adalah biaya HTTP lokal, validasi, dan penulisan riwayat.

Tes otomatis backend dijalankan di laptop: **10 passed** dalam 1,77 detik, dengan satu peringatan deprecation dari `starlette.testclient` tentang `httpx` yang tidak memengaruhi hasil. Tangkapan layar ketiga halaman disimpan di luar Git untuk Bab 4.5. [Hasil parity](artifacts/api_parity/parity.json) · [Per pertanyaan](artifacts/api_parity/parity.csv)
