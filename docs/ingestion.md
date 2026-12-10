# Ingestion

Ingestion adalah proses memasukkan sumber data ke chatbot supaya bisa dicari dan ditanyakan.

## Daftar isi

1. [SQL](#1-sql)
2. [CSV/Excel](#2-csvexcel)
3. [PDF](#3-pdf) (3a. PDF teks, 3b. PDF scan)
4. [DOCX](#4-docx)
5. [TXT](#5-txt)
6. [Proses lanjutan dokumen](#6-proses-lanjutan-dokumen-pdf-docx-txt)
7. [Chunking](#7-chunking)
8. [Instalasi](#8-instalasi)
9. [Pengisian properties.env](#9-pengisian-propertiesenv)

> **Penting:** isi data asli **dikirim ke LLM**. Untuk SQL dan CSV/Excel berupa contoh baris dan nilai kolom, untuk dokumen berupa bagian awal isi dokumen.

---

# 1. SQL

File: [`sql_ingest.py`](../app/ingestion/sql_ingest.py). Database yang didukung: **MySQL**.

## Alur SQL

```
1. Isi form koneksi MySQL
      │  tes koneksi → cek hak akses → simpan source + password terenkripsi
      │
2. Baca struktur database                                   (tanpa LLM)
      │
3. Pilih tabel + tandai kolom sensitif
      │
4. Profiling: ambil nilai dan contoh baris                  (tanpa LLM)
      │
5. LLM buat draf deskripsi                                  (1 panggilan per tabel baru)
      │
6. Review: edit / setujui → "Simpan ke katalog"
      │
7. Embedding → simpan ke Qdrant
```

## Teknologi SQL

| Teknologi | Kegunaan |
|---|---|
| Streamlit | halaman Data Sources |
| SQLAlchemy | membaca struktur tabel dan menjalankan query |
| PyMySQL | driver koneksi ke MySQL |
| cryptography (Fernet) | mengenkripsi password database |
| SQLite | menyimpan daftar source dan riwayat proses |
| LangChain `ChatOpenAI` | memanggil LLM pembuat deskripsi |
| Pydantic | memastikan bentuk balasan LLM |
| HuggingFace `multilingual-e5-base` | embedding, berjalan di aplikasi sendiri |
| Qdrant | menyimpan deskripsi dan vektornya |

## Koneksi database

Isian: nama source, host, port, database, user, password.

- Nama source tidak boleh sama dengan yang sudah ada.
- Aplikasi mengetes koneksi (batas 10 detik).
- Kalau akun punya akses tulis, muncul **peringatan**, tetapi proses tetap lanjut. Gunakan akun yang hanya bisa membaca.
- Password disimpan terenkripsi.
- Source sudah tersimpan di tahap ini, walaupun proses selanjutnya dibatalkan.

## Struktur yang dibaca

- daftar tabel (view tidak ikut)
- nama kolom, tipe, boleh kosong atau tidak
- primary key dan foreign key
- komentar tabel dan kolom
- perkiraan jumlah baris

## Kolom sensitif SQL

Yang otomatis terpilih hanya kolom yang namanya mengandung `email`, `phone`, `nik`, atau `card_number`. Kolom seperti `nama`, `alamat`, `no_hp`, `nomor_telepon`, nomor rekening, atau gaji **harus dipilih sendiri**.

## Profiling SQL

Kolom sensitif dilewati.

| Tipe kolom | Yang diambil |
|---|---|
| Teks | semua nilai unik beserta jumlahnya, kalau macamnya tidak lebih dari 50 |
| Tanggal | tanggal paling awal dan paling akhir |
| Angka | min, max, rata-rata |
| Semua tipe | persentase nilai kosong |

Selain itu diambil **3 baris contoh** berisi isi data asli.

Tiap query dibatasi 10 detik. Kalau ada yang gagal, bagian itu dikosongkan dan status proses menjadi `partial`.

## Draf deskripsi SQL

- **1 tabel baru = 1 panggilan LLM.** 4 tabel berarti 4 panggilan.
- Deskripsi tabel dan semua kolomnya dibuat sekaligus.
- Isi paragraf: data apa, periode, istilah atau kode penting, contoh pertanyaan.
- Kalau gagal, dicoba sekali lagi. Kalau tetap gagal, diisi manual.

## Persetujuan SQL

- Klik **Setujui** atau **Setujui semua**, lalu **Simpan ke katalog**.
- Deskripsi minimal 20 kata.
- Tabel baru yang tidak disetujui tidak disimpan (berlabel "Butuh deskripsi").

## Penyimpanan SQL

Satu tabel menjadi satu entri di Qdrant: deskripsi, kolom, hasil profiling, primary key, foreign key, jumlah baris, dan 3 baris contoh. Data tabel selengkapnya **tetap di MySQL**.

## Data SQL yang dikirim ke LLM

Contoh dengan data karangan, `no_hp` **tidak** ditandai sensitif:

```
Kolom:
- no_hp (VARCHAR) | nilai: 081234567890, 081298765432
- kota (VARCHAR) | nilai: Jakarta, Bandung

Contoh baris:
{"no_hp": "081234567890", "kota": "Jakarta"}
{"no_hp": "081298765432", "kota": "Bandung"}
```

Kalau `no_hp` ditandai sensitif:

```
Kolom:
- no_hp (VARCHAR) [sensitif: nilai tidak ditampilkan]
- kota (VARCHAR) | nilai: Jakarta, Bandung

Contoh baris:
{"kota": "Jakarta"}
{"kota": "Bandung"}
```

Data ini dikirim saat membuat draf, dan **setiap kali** SQL Agent memakai tabel tersebut. Hasil query juga dikirim ke Orchestrator dan Answer Agent.

**Tanda sensitif bukan pengunci akses.** Kolomnya masih bisa di-query. Untuk data rahasia, cabut akses akun database ke kolom atau tabel tersebut.

## Refresh metadata

| Kondisi | Yang terjadi |
|---|---|
| Tabel lama | deskripsi dipertahankan, profiling diperbarui, tanpa LLM |
| Tabel baru | dibuatkan draf, perlu disetujui |
| Tabel hilang atau tidak dipilih | dihapus dari katalog |
| Kolom sensitif | terisi dari pilihan sebelumnya |

---

# 2. CSV/Excel

File: [`file_ingest.py`](../app/ingestion/file_ingest.py)

## Alur CSV/Excel

```
1. Upload file
      │
2. Atur cara baca → preview 10 baris → pilih mode + kolom sensitif
      │
3. Rapikan data                                             (tanpa LLM)
      │
4. Profiling: ambil nilai dan contoh baris                  (tanpa LLM)
      │
5. LLM buat draf deskripsi                                  (hanya dataset baru)
      │
6. Review: edit / setujui
      │
7. Simpan file asli + Parquet ke MinIO
      │
8. Embedding → simpan ke Qdrant
```

## Teknologi CSV/Excel

| Teknologi | Kegunaan |
|---|---|
| Streamlit | halaman upload |
| pandas | membaca, merapikan, dan profiling data |
| `csv.Sniffer` (bawaan Python) | menebak delimiter CSV |
| openpyxl | membaca `.xlsx` |
| xlrd | membaca `.xls` |
| pyarrow | menyimpan data sebagai Parquet |
| MinIO | menyimpan file asli dan Parquet |
| SQLite | riwayat proses |
| LangChain `ChatOpenAI` | memanggil LLM pembuat deskripsi |
| HuggingFace `multilingual-e5-base` | embedding |
| Qdrant | menyimpan deskripsi dan vektornya |

## Upload dan mode

- Format `.csv`, `.xlsx`, `.xls`, maksimal **50 MB**.
- CSV: encoding dan delimiter dideteksi otomatis, bisa diubah.
- Excel: pilih sheet. **1 sheet = 1 dataset.**

| Mode | Kegunaan | Syarat |
|---|---|---|
| Dataset baru | data baru | nama dataset belum dipakai |
| Append | menambah baris | nama kolom sama, tipe sama (`int` dan `float` boleh) |

## Perapian data

- Nama kolom diseragamkan: `Total Harga` menjadi `total_harga`.
- Nama kosong menjadi `col_1`, nama kembar diberi akhiran `_2`.
- Baris dan kolom yang kosong semua dibuang.
- Tipe ditebak (angka, tanggal, teks) kalau minimal **95%** isinya cocok. Sisanya yang tidak terbaca **menjadi kosong**.

### Format angka dan tanggal

> **Penting:** angka dibaca dengan format Inggris (koma = ribuan, titik = desimal).

| Isi CSV | Terbaca sebagai |
|---|---|
| `1,500` | 1500 |
| `1.500` | **1,5** (salah kalau maksudnya seribu lima ratus) |
| `1.500.000` | teks |
| `2,5` | teks |
| `00123` | teks |
| `2026-12-01` | 1 Desember 2026 |
| `01/12/2026` | 1 Desember 2026 |
| `1 Des 2026` | tidak dikenali |

Saran: tulis angka tanpa pemisah ribuan (`1500000`), desimal pakai titik (`2.5`), tanggal `YYYY-MM-DD`.

## Kolom sensitif CSV/Excel

Yang otomatis terpilih hanya kolom yang namanya mengandung `email`, `phone`, `nik`, atau `card_number`. Kolom lain **harus dipilih sendiri**.

> **Masalah pada mode Append:** pilihan kolom sensitif diisi ulang dari deteksi nama, lalu menimpa pilihan sebelumnya. Pilih lagi setiap append. (Temuan dari pembacaan kode, belum dicoba di aplikasi.)

## Profiling CSV/Excel

Kolom sensitif dilewati.

| Tipe kolom | Yang diambil |
|---|---|
| Teks | semua nilai unik beserta jumlahnya, kalau macamnya tidak lebih dari 50 |
| Tanggal | tanggal paling awal dan paling akhir |
| Angka | min, max, rata-rata |
| Semua tipe | persentase nilai kosong |

Selain itu diambil **3 baris pertama** sebagai contoh. Pada append, profiling dihitung dari gabungan data lama dan baru.

## Draf deskripsi dan persetujuan CSV/Excel

- **1 dataset baru = 1 panggilan LLM.** Append tidak memanggil LLM.
- Deskripsi dataset baru wajib disetujui, minimal 20 kata.
- Append memakai deskripsi lama, bisa diedit.
- Kalau ID di file baru sudah ada di data lama, muncul peringatan, tetapi barisnya **tidak dibuang**.

## Penyimpanan CSV/Excel

| Tempat | Isi |
|---|---|
| MinIO `raw/` | file asli |
| MinIO `parts/` | data yang sudah dirapikan (Parquet), satu file per upload |
| Qdrant | deskripsi, kolom, hasil profiling, daftar file, 3 baris contoh |

**Seluruh data disalin**, termasuk kolom sensitif.

## Data CSV/Excel yang dikirim ke LLM

- Saat membuat draf: nama kolom, nilai unik, rentang tanggal, 3 baris contoh.
- Setiap kali Data Agent memakai dataset: ditambah statistik.
- Setelah kode dijalankan: hasil olahan dikirim ke Orchestrator dan Answer Agent.

Kolom sensitif tidak ikut dalam nilai dan contoh baris, tetapi datanya tetap dimuat saat diolah. Untuk data rahasia, **buang kolomnya sebelum upload**.

---

# 3. PDF

File: [`extract_pdf.py`](../app/utils/extract_pdf.py)

- Maksimal **50 MB** dan **500 halaman**.
- PDF berpassword ditolak.

Aplikasi memeriksa **tiap halaman**:

```
Halaman PDF
      │
Teks yang bisa diambil < 50 karakter DAN halaman punya gambar?
  ├─ TIDAK → 3a. PDF teks
  └─ YA    → 3b. PDF scan (OCR)
```

Satu file bisa campuran: halaman 1 teks, halaman 2 scan.

## 3a. PDF teks

### Alur PDF teks

```
Halaman
  │
Cari tabel
  │
Ambil baris teks di luar tabel (beserta ukuran font dan tebal)
  │
Buang header, footer, dan nomor halaman
  │
Tandai tiap bagian: heading / daftar / paragraf / tabel
```

### Teknologi PDF teks

| Teknologi | Kegunaan |
|---|---|
| PyMuPDF (`pymupdf`) | membuka PDF, mengambil teks, tabel, dan daftar isi |
| LangChain `BaseLoader` / `Document` | bentuk standar hasil ekstraksi |

### Pengenalan isi

**Tabel** diakui kalau minimal 2 baris dan 2 kolom. Hasilnya diubah ke format tabel Markdown.

**Header dan footer** dibuang kalau berada di 8% bagian atas atau bawah halaman **dan** muncul di minimal separuh halaman, atau berupa nomor halaman.

**Heading** ditentukan dengan salah satu cara:

- Kalau PDF punya daftar isi bawaan (bookmark), **hanya** itu yang dipakai.
- Kalau tidak, baris pendek (maksimal 12 kata) dianggap heading kalau:
  - fontnya minimal 1,15 kali font isi, atau
  - dicetak tebal dan tidak diakhiri titik, atau
  - berpola `BAB I` atau bernomor bertingkat seperti `2.1`.

**Daftar** dikenali dari awalan `1.`, `a)`, `-`, atau `•`.

Kata yang terpotong di ujung baris digabung lagi (`transak-` + `si`).

> Gambar berisi tulisan di halaman yang sudah punya teks **tidak di-OCR**.

## 3b. PDF scan

### Alur PDF scan

```
Halaman berupa gambar
      │
Diubah ke gambar 300 DPI
      │
OCR Tesseract (bahasa Indonesia + Inggris)
      │
Hasilnya menjadi paragraf
```

### Teknologi PDF scan

| Teknologi | Kegunaan |
|---|---|
| PyMuPDF | menjalankan OCR (mesin Tesseract **sudah ada di dalamnya**) |
| Data bahasa Tesseract | file `ind.traineddata` dan `eng.traineddata` |

Program `tesseract.exe` **tidak wajib** diinstal. Yang dibutuhkan data bahasanya. Cara pasang ada di [Instalasi](#8-instalasi).

### Keterbatasan hasil scan

- Semua hasil OCR dianggap **paragraf**. Tidak ada heading dan tidak ada tabel.
- Tabel hasil scan menjadi teks biasa, sehingga susunan kolomnya bisa hilang.
- Header, footer, dan nomor halaman tidak dibuang.
- Akurasi tergantung kualitas scan.
- Kalau lebih dari separuh halaman hasil scan, muncul peringatan di layar.
- Kalau data bahasa tidak ditemukan, upload gagal dengan pesan error.
- OCR dijalankan **dua kali**: saat "Proses" dan saat "Simpan & Index". Dokumen scan tebal akan terasa lama.

Potongan hasil OCR ditandai, sehingga Answer Agent bisa menyebut bahwa sumbernya hasil scan.

---

# 4. DOCX

File: [`extract_docx.py`](../app/utils/extract_docx.py)

DOCX dibaca langsung dengan **python-docx**.
## Alur DOCX

```
File .docx
      │
Baca isi dokumen berurutan dari atas ke bawah
      │
Tiap paragraf: heading / daftar / paragraf biasa
Tiap tabel: ubah ke tabel Markdown
```

## Teknologi DOCX

| Teknologi | Kegunaan |
|---|---|
| python-docx | membaca paragraf, style, dan tabel |
| `zipfile` (bawaan Python) | memastikan file benar-benar DOCX |
| LangChain `BaseLoader` / `Document` | bentuk standar hasil ekstraksi |

## Pengenalan isi

| Bagian | Cara dikenali |
|---|---|
| Heading | style `Heading 1`, `Heading 2`, `Judul 1`, `Title`, dan sejenisnya |
| Daftar | penomoran Word atau style `List` / `Daftar` |
| Tabel | tabel Word |
| Paragraf | selain itu |

> **Penting:** heading harus memakai **style Heading**. Tulisan yang hanya ditebalkan atau dibesarkan dianggap paragraf biasa.

## Yang tidak ikut terbaca

- header, footer, footnote
- gambar dan tulisan di dalam gambar (tidak ada OCR)
- kotak teks (text box)
- nomor otomatis pada daftar atau heading
- nomor halaman

Format lama `.doc` tidak didukung. Simpan ulang sebagai `.docx`.

---

# 5. TXT

File: [`extract_txt.py`](../app/utils/extract_txt.py)

## Alur TXT

```
File .txt
      │
Baca teks (coba UTF-8, lalu Windows-1252)
      │
Periksa baris per baris: heading / daftar / paragraf
```

## Teknologi TXT

Hanya fitur bawaan Python (decode teks dan regex), dibungkus `BaseLoader` dari LangChain.

## Pengenalan isi

| Bagian | Cara dikenali |
|---|---|
| Heading | diawali `#`, atau `BAB I`, atau bernomor (`1.`, `2.1`) dengan baris kosong di atas dan bawah, atau HURUF KAPITAL (maks. 8 kata) diikuti baris kosong |
| Daftar | diawali `1.`, `a)`, `-`, `•`, atau `*` |
| Paragraf | baris-baris berurutan digabung sampai baris kosong |

TXT tidak mengenali tabel.

---

# 6. Proses lanjutan dokumen (PDF, DOCX, TXT)

File: [`document_ingest.py`](../app/ingestion/document_ingest.py)

## Alur

```
Upload + isi judul, divisi, kategori
      │
Cek duplikat
      │
Ekstraksi (bagian 3, 4, atau 5) → bersihkan teks → susun per bab
      │
LLM buat draf deskripsi                                     (1 panggilan per dokumen)
      │
Review → "Simpan & Index"
      │
Simpan file asli ke MinIO → chunking → embedding → Qdrant
```

Sebelum "Simpan & Index", tidak ada file yang disimpan.

## Isian dan cek duplikat

- Judul diambil dari metadata file, atau nama file.
- Divisi wajib diisi.
- Kategori: SOP, Kebijakan, Laporan, FAQ, Lainnya.

| Kondisi | Yang terjadi |
|---|---|
| Isi file persis sama dengan yang sudah ada | ditolak |
| Nama file dan divisi sama, isi berbeda | pilih **Update versi** atau **Dokumen baru** |

## Kegunaan divisi dan kategori

Keduanya bukan sekadar identitas, karena bisa mempengaruhi pencarian.

| Kegunaan | Pengaruh |
|---|---|
| Tampil di daftar dokumen yang dibaca Orchestrator, contoh `SOP Refund (SOP, Finance)` | LLM bisa memakainya untuk memilih dokumen |
| Ikut di-embed bersama judul dan deskripsi dokumen | sedikit mempengaruhi pencarian dokumen, tidak pencarian isi chunk |
| Filter di `search_docs` | berpengaruh besar, hanya kalau LLM mengisinya |
| Cek duplikat (divisi) | menentukan apakah dianggap dokumen yang sama |
| Draf deskripsi (kategori) | dikirim ke LLM pembuat deskripsi |

Hal yang perlu diperhatikan:

- Filter harus **sama persis**. `Finance`, `finance`, dan `Keuangan` dianggap tiga divisi berbeda.
- Kalau LLM mengisi filter yang salah, hasilnya "tidak ditemukan". Tidak ada pencarian ulang otomatis tanpa filter.
- Divisi diketik bebas, jadi **seragamkan penulisannya**.
- Divisi **bukan hak akses**. Semua pengguna chat bisa mendapat jawaban dari dokumen divisi mana pun.

## Pembersihan teks

Karakter aneh dan karakter kontrol dibuang, spasi berlebih dirapatkan.

## Draf deskripsi

Yang dikirim ke LLM:

- judul, nama file, kategori
- daftar heading (level 1 dan 2)
- **1500 token pertama isi dokumen**

Dokumen tidak punya pilihan "sensitif". Saat ditanya, potongan dokumen yang relevan juga dikirim ke LLM. **Jangan upload dokumen yang isinya tidak boleh keluar** ke layanan LLM.

## Penyimpanan dokumen

| Tempat | Isi |
|---|---|
| MinIO | file asli, per versi |
| Qdrant: potongan | tiap chunk beserta bab, halaman, divisi, kategori |
| Qdrant: dokumen | judul, deskripsi, daftar heading |
| SQLite | riwayat proses |

- Saat update versi, potongan versi lama dihapus dari Qdrant.
- Kalau penyimpanan gagal di tengah, potongan yang sudah masuk dibersihkan.
- **Hapus dokumen** menghapus semua versi, potongan, dan file asli.

---

# 7. Chunking

File: [`chunker.py`](../app/utils/chunker.py)

Chunking adalah memotong dokumen menjadi bagian kecil supaya bisa dicari.

## Alur

```
Hasil ekstraksi
      │
Susun pohon bab berdasarkan heading
      │
Gabungkan bab yang terlalu kecil
      │
Isi bab muat 400 token?
  ├─ YA    → 1 chunk
  └─ TIDAK → potong per paragraf/daftar → per kalimat → per kata
      │
Tabel dipotong terpisah
```

## Ukuran

| Aturan | Nilai |
|---|---|
| Maksimal per chunk (termasuk judul di atasnya) | 400 token |
| Overlap antar chunk | sampai 60 token |
| Bab dianggap kecil | kurang dari 100 token |

Token dihitung dengan tokenizer model embedding (`multilingual-e5-base`).

## Aturan

1. **Per bab.** Chunk tidak melewati batas bab, kecuali bab kecil yang digabung. Teks sebelum heading pertama masuk ke bab berjudul sama dengan dokumen.
2. **Bab kecil digabung** dengan bab sesudahnya yang selevel dan satu induk, sampai cukup besar atau penuh.
3. **Potong di batas wajar.** Utuh per paragraf atau item daftar. Kalau satu paragraf terlalu besar, dipotong per kalimat. Singkatan seperti `No.`, `Rp.`, `dll.` tidak dianggap akhir kalimat. Kalau satu kalimat masih terlalu besar, dipotong per kata.
4. **Overlap.** Chunk lanjutan diawali kalimat terakhir chunk sebelumnya, supaya konteksnya tidak putus.
5. **Judul konteks.** Tiap chunk diberi jalur bab saat di-embed.

## Aturan tabel

- Tabel menjadi chunk sendiri, tidak dicampur dengan teks.
- Tabel besar dipotong per baris, dan **baris judul kolom diulang** di tiap potongan.
- Tidak ada overlap.
- Kalau **satu baris** saja melebihi batas, sel terpanjang **dipotong**, sehingga sebagian isinya hilang.

## Contoh (ilustrasi)

Dokumen `SOP Refund`:

```
BAB 1 Ketentuan                      (panjang, 700 token)
  1.1 Syarat                         
  1.2 Biaya                          (40 token)
  1.3 Waktu                          (50 token)
[tabel biaya di 1.2]
```

Hasil kira-kira:

```
Chunk 1: SOP Refund > BAB 1 Ketentuan > 1.1 Syarat (bagian 1/2)
Chunk 2: SOP Refund > BAB 1 Ketentuan > 1.1 Syarat (bagian 2/2)   ← diawali overlap
Chunk 3: SOP Refund > BAB 1 Ketentuan                              ← 1.2 + 1.3 digabung
Chunk 4: SOP Refund > BAB 1 Ketentuan > 1.2 Biaya                  ← tabel
```

Heading yang terbaca dengan baik menghasilkan chunk yang lebih rapi. Dokumen tanpa heading (termasuk hasil scan) dianggap satu bab besar yang dipotong berurutan.

---

# 8. Instalasi

## Library Python

```powershell
pip install -r requirements.txt
```

Qdrant, MinIO, dan MySQL harus sudah berjalan. SQLite sudah bawaan Python.

## Data bahasa Tesseract (untuk PDF scan)

### Windows, cara ringan

Unduh dua file data bahasa saja:

```powershell
New-Item -ItemType Directory -Force "$HOME\tessdata"
$base = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"
Invoke-WebRequest "$base/ind.traineddata" -OutFile "$HOME\tessdata\ind.traineddata"
Invoke-WebRequest "$base/eng.traineddata" -OutFile "$HOME\tessdata\eng.traineddata"
```

Lalu isi di `config/properties.env` (ganti `NAMAUSER`):

```
TESSDATA_PREFIX=C:/Users/NAMAUSER/tessdata
```

### Windows, lewat installer

```powershell
winget install UB-Mannheim.TesseractOCR
```

Pastikan data bahasa **Indonesian** ikut terpasang. Kalau belum, salin `ind.traineddata` ke folder `tessdata` hasil instalasi, lalu arahkan `TESSDATA_PREFIX` ke folder itu.

### Linux / Docker

```bash
apt-get install tesseract-ocr tesseract-ocr-ind tesseract-ocr-eng
```

### Cek

Upload satu PDF scan. Kalau data bahasa tidak ditemukan, akan muncul pesan "OCR membutuhkan Tesseract terpasang...".

---

# 9. Pengisian properties.env

Salin contoh, lalu isi:

```powershell
Copy-Item config\properties.env.example config\properties.env
```

**Jangan commit `properties.env`**, karena berisi password dan kunci. Setelah mengubahnya, restart aplikasi.

| Kunci | Wajib | Isi / contoh |
|---|---|---|
| `APP_NAME`, `APP_VERSION`, `APP_PORT`, `DEBUG`, `API_PREFIX` | tidak | boleh kosong |
| `MODEL_API_KEY` | ya | kunci API layanan LLM |
| `MODEL_BASE_URL` | ya | alamat API yang kompatibel OpenAI |
| `MODEL_MODEL` | ya | nama model LLM |
| `EMBEDDING_MODEL` | ya | `intfloat/multilingual-e5-base` |
| `EMBEDDING_PASSAGE_PREFIX` | ya | `"passage: "` (pakai tanda kutip, diakhiri spasi) |
| `EMBEDDING_QUERY_PREFIX` | ya | `"query: "` (pakai tanda kutip, diakhiri spasi) |
| `QDRANT_URL` | ya | `http://localhost:6333` |
| `QDRANT_API_KEY` | tidak | kosongkan untuk Qdrant lokal tanpa kunci |
| `QDRANT_COLLECTION` | ya | `data-analytics` |
| `MINIO_ENDPOINT` | ya | `localhost:9000` (tanpa `http://`) |
| `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY` | ya | akun MinIO |
| `MINIO_SECURE` | tidak | `true` kalau pakai HTTPS |
| `MINIO_BUCKET_DATASETS` | ya | `datasets` |
| `MINIO_BUCKET_DOCUMENTS` | ya | `documents` |
| `SQLITE_PATH` | ya | `./data/app.db` |
| `FERNET_KEY` | ya | kunci enkripsi, lihat di bawah |
| `TESSDATA_PREFIX` | tidak | folder berisi file `.traineddata` |
| `APP_TIMEZONE` | ya | `Asia/Jakarta` |
| `LOG_PATH` | ya | `./logs/data_analytics.log` |

Membuat `FERNET_KEY`:

```powershell
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Buat sekali saja. Kalau kuncinya diganti, password database yang sudah tersimpan **tidak bisa dibaca lagi**.

Database MySQL yang ditanyakan **tidak** diisi di file ini, melainkan lewat form di halaman Data Sources.
