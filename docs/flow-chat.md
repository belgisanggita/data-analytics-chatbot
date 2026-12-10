# Alur Chat

Perjalanan satu pesan user, dari diketik sampai jawaban tampil di layar.

File utama: [`1_chat.py`](../app/ui/pages/1_chat.py) (tampilan) · [`graph.py`](../app/agent/graph.py) (alur)

## Alur besar

```
User mengetik pesan
      │
Muat deskripsi semua sumber (disimpan sementara 60 detik)
      │
Classifier Agent ─────────────────────────────────── 1 panggilan LLM
      │
      ├─ sapaan / terima kasih ──→ balasan siap pakai ───────┐
      ├─ menolak tawaran ────────→ balasan siap pakai ───────┤
      ├─ maksud belum jelas ─────→ bot bertanya balik ───────┤
      ├─ minta rangkuman chat ───→ History Summarizer ───────┤
      │                                                      │
      └─ pertanyaan                                          │
             │                                               │
         Orchestrator Agent                                  │
             │  buat PLAN                                    │
             │  loop tool                                    │
             │    ├─ query_data  → SQL Agent / Data Agent    │
             │    └─ search_docs → cari di dokumen           │
             │                                               │
         Answer Agent                                        │
             │  tulis jawaban → cek angka                    │
             │                                               │
             └───────────────────────────────────────────────┤
                                                             │
                                    Tampilkan jawaban + sumber
                                    Simpan ke riwayat percakapan
```

## Teknologi

| Teknologi | Kegunaan |
|---|---|
| Streamlit | tampilan chat, progres, tabel, grafik |
| LangGraph (`StateGraph`) | mengatur urutan langkah dan percabangan |
| LangChain (`create_agent`) | loop pemanggilan tool di Orchestrator |
| LLM lewat API kompatibel OpenAI | semua agent |
| Pydantic | memastikan bentuk balasan LLM |
| Qdrant + `multilingual-e5-base` | deskripsi sumber dan pencarian dokumen |
| MySQL, SQLAlchemy, sqlglot | menjalankan dan memeriksa query |
| pandas, MinIO | mengolah file CSV/Excel |

## 1. Pesan masuk

- Aplikasi dijalankan dengan `python app.py`, lalu buka halaman **Chat**.
- Deskripsi semua tabel, dataset, dokumen, dan glossary dimuat dari Qdrant. Hasilnya dipakai ulang selama 60 detik, dan langsung diperbarui setelah ada perubahan di halaman Data Sources.
- Kalau Qdrant tidak bisa dihubungi, proses berhenti dengan pesan error.

## 2. Memahami pesan

[Classifier Agent](classifier-agent.md) membaca pesan dan **3 percakapan terakhir**, lalu menentukan jalurnya.

Ia juga mengubah pesan menjadi pertanyaan lengkap (**topic**):

```
Sebelumnya : "berapa transaksi bulan November 2026?"
User       : "kalau yang web?"
Topic      : "berapa transaksi kanal web pada November 2026?"
```

## 3. Jalur tanpa pengambilan data

| Jalur | Balasan | Panggilan LLM |
|---|---|---|
| Sapaan, terima kasih, perpisahan | teks siap pakai di [`replies.py`](../app/utils/replies.py) | 1 |
| Menolak tawaran | teks siap pakai | 1 |
| Maksud belum jelas | pertanyaan balik dari Classifier | 1 |
| Minta rangkuman percakapan | [History Summarizer](history-summarizer-agent.md) | 2 (1 kalau belum ada riwayat) |

## 4. Mengumpulkan bahan jawaban

[Orchestrator Agent](orchestrator-agent.md):

1. Memilih sumber berdasarkan deskripsi, lalu membuat **PLAN**.
2. Memanggil tool satu per satu, maksimal **8 kali**.
3. Mengecek apakah ada sumber di PLAN yang terlewat.

| Tool | Dikerjakan oleh | Detail |
|---|---|---|
| `query_data` ke tabel database | [SQL Agent](sql-agent.md) | menulis SQL, maksimal 3 percobaan |
| `query_data` ke file | [Data Agent](data-agent.md) | menulis Python, maksimal 3 percobaan |
| `search_docs` | pencarian di Qdrant | tanpa LLM |

Riwayat percakapan hanya diberikan ke Orchestrator kalau pertanyaannya nyambung dengan sebelumnya.

## 5. Menyusun jawaban

[Answer Agent](answer-agent.md) menulis jawaban dari hasil yang terkumpul. Aplikasi lalu mengecek semua angka. Kalau ada yang tidak cocok, jawaban ditulis ulang satu kali.

Answer Agent tidak membaca riwayat percakapan, hanya pertanyaan, rencana, dan hasil tool.

## 6. Tampilan di layar

### Progres saat menunggu

```
✓ Memahami pertanyaan
✓ Rencana: data (core_db.transactions) → dokumen
✓ Hitung transaksi gagal per kanal November 2026
✓ Cari dokumen soal PAYMENT_TIMEOUT
⟳ Menyusun jawaban
```

Jawaban muncul sekaligus setelah selesai (tidak mengetik bertahap).

### Isi jawaban

| Bagian | Keterangan |
|---|---|
| Jawaban | teks utama, diakhiri pertanyaan lanjutan |
| Insight | poin temuan |
| Catatan | keterbatasan jawaban |
| Langkah analisis | isi PLAN (bisa dibuka-tutup) |
| Sumber | dokumen beserta bab dan halaman, query SQL atau kode Python beserta hasilnya, tombol "Buka" ke file asli |
| Grafik garis | otomatis kalau hasilnya punya kolom tanggal dan angka |

Daftar sumber disusun oleh aplikasi dari data yang benar-benar diambil, bukan ditulis bebas oleh LLM.

## 7. Riwayat percakapan

- Disimpan di sesi browser saja, **tidak di database**.
- Hilang kalau halaman di-refresh, aplikasi di-restart, atau tombol hapus diklik.

| Dipakai oleh | Yang dibaca |
|---|---|
| Classifier | 3 percakapan terakhir |
| Orchestrator | 3 percakapan terakhir + filter yang sedang aktif (kalau nyambung) |
| History Summarizer | semua percakapan, maksimal 4000 token |

Yang disimpan sebagai bahan riwayat adalah pertanyaan dan **ringkasan** jawaban (maksimal 300 token), bukan seluruh data. Sapaan, penolakan, dan pertanyaan balik tidak ikut.

### Tawaran lanjutan

```
Bot  : "... Mau saya lihat per kanal?"     ← tawaran disimpan
User : "iya"
Topic: pertanyaan lengkap dari tawaran tadi
```

Tawaran hanya berlaku untuk **satu pesan berikutnya**.

## Contoh lengkap

Ilustrasi dengan data karangan.

Pertanyaan: *"kenapa transaksi gagal naik bulan lalu?"*

| Urutan | Yang terjadi |
|---|---|
| 1 | Classifier: pertanyaan baru, topic "kenapa transaksi gagal naik pada November 2026?" |
| 2 | Orchestrator membuat PLAN: data transaksi + dokumen insiden |
| 3 | SQL Agent: bandingkan transaksi gagal Oktober dan November |
| 4 | SQL Agent: pecah per kanal dan kode error → app, `PAYMENT_TIMEOUT` |
| 5 | `search_docs`: cari dokumen soal timeout di app |
| 6 | Orchestrator menyatakan selesai |
| 7 | Answer Agent menulis jawaban, aplikasi mengecek angka |
| 8 | Jawaban dan sumber tampil, percakapan disimpan |

## Jumlah panggilan LLM per pertanyaan

Kalau semuanya lancar:

| Skenario | Classifier | Orchestrator | SQL/Data Agent | Answer | Total |
|---|---|---|---|---|---|
| Sapaan | 1 | 0 | 0 | 0 | **1** |
| 1 kali cari dokumen | 1 | 3 | 0 | 1 | **5** |
| 1 kali ambil data | 1 | 3 | 1 | 1 | **6** |
| 2 kali ambil data + 1 kali cari dokumen | 1 | 5 | 2 | 1 | **9** |

Angka bertambah kalau ada kode yang diperbaiki, jawaban ditulis ulang, atau permintaan diulang.

Pemakaian token per agent dan totalnya tercatat di file log (`LOG_PATH`).

## Penanganan error

| Kejadian | Yang dilihat user |
|---|---|
| Classifier gagal | tidak terlihat, pesan dianggap pertanyaan baru |
| Orchestrator gagal | "Maaf, terjadi kesalahan saat menyusun rencana..." |
| Satu tool gagal | tanda ⚠ di progres, proses lanjut |
| Batas 8 tool tercapai | dijawab dengan hasil yang ada |
| Answer Agent gagal | hasil mentah dari sumber ditampilkan |
| Angka tidak bisa diverifikasi | jawaban tampil dengan catatan peringatan |
| Batas pemakaian model (429) | pesan untuk mencoba lagi nanti |
| Error lain | "Maaf, terjadi kesalahan saat memproses pertanyaan Anda..." |

## Data yang keluar ke LLM

| Agent | Menerima |
|---|---|
| Classifier | pesan user, ringkasan riwayat |
| History Summarizer | ringkasan riwayat |
| Orchestrator | pertanyaan, deskripsi sumber, glossary, hasil tool (dipotong) |
| SQL / Data Agent | tugas, deskripsi kolom, nilai kolom, **contoh baris** |
| Answer Agent | pertanyaan, rencana, **hasil query dan potongan dokumen** |

Detail soal contoh baris dan kolom sensitif ada di [ingestion.md](ingestion.md).
