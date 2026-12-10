# Orchestrator Agent

File: [`orchestrator_agent.py`](../app/agent/tools/orchestrator_agent.py)

## Alur

```
Pertanyaan user
      │
Muat SEMUA deskripsi (tabel, dataset, dokumen, glossary)
      │
Total > 6000 token?
  ├─ TIDAK → semua deskripsi dipakai      (tanpa vector search)
  └─ YA    → vector search, 5 per jenis
      │
LLM buat PLAN: pilih sumber dari deskripsi tadi
      │
Loop tool
  ├─ query_data  → LLM tulis SQL/Python → eksekusi
  └─ search_docs → SELALU vector search ke isi dokumen
```

## Tugas Orchestrator

Orchestrator mengumpulkan bahan untuk menjawab pertanyaan user. Ia memutuskan data apa yang perlu diambil, lalu mengambilnya.

Ia **tidak menulis jawaban**. Jawaban ditulis oleh Answer Agent.

## Alasan Orchestrator melakukan looping

Karena langkah berikutnya sering tergantung hasil sebelumnya. Contoh pertanyaan "kenapa transaksi turun?":

1. Cek transaksi per kanal. Ternyata yang turun kanal app.
2. Cek error di kanal app. Ternyata banyak timeout.
3. Cari dokumen soal timeout tersebut.

SQL Agent dan Data Agent hanya mengerjakan satu tugas: menulis kode dan menjalankannya. Mereka mengulang hanya kalau kodenya error.

## Memilih sumber

Setiap tabel, dataset, dan dokumen punya **deskripsi**. LLM membaca pertanyaan dan semua deskripsi itu, lalu memilih mana yang cocok.

Jadi **deskripsi harus jelas**. Kalau deskripsinya kabur, LLM bisa salah pilih.

Kolom yang ditandai sensitif tidak dikirim ke LLM.

## PLAN

PLAN adalah rencana kerja yang dibuat LLM sebelum mengambil data. Isinya:

| Isian | Artinya |
|---|---|
| `needs_data` | Perlu data angka atau tidak |
| `needs_docs` | Perlu dokumen atau tidak |
| `data_sources` | Tabel atau dataset yang dipakai |
| `doc_candidates` | Dokumen yang mungkin relevan |
| `order` | Langkahnya berurutan atau terpisah (tool tetap dijalankan satu per satu) |
| `steps` | Langkah-langkah yang akan dilakukan |
| `reason` | Alasan memilih sumber tersebut |

Aturan yang diberikan ke LLM:

- Angka hasil hitungan (total, rata-rata, tren) harus dari data, bukan dokumen.
- Angka aturan (target, biaya, batas waktu) diambil dari sumber yang memuatnya.
- Prosedur, kebijakan, dan penjelasan penyebab dicari di dokumen.
- Pilih sumber dari deskripsinya, bukan dari namanya saja.
- Untuk pertanyaan "kenapa": ukur dulu perubahannya, cari kapan mulainya, cari bagian yang paling berpengaruh, baru cari penyebabnya.

PLAN boleh berubah saat dijalankan, misalnya kalau datanya ternyata kosong.

## Dua tool

**`query_data`** untuk mengambil angka.

- Tabel SQL dikerjakan SQL Agent, file CSV/Excel dikerjakan Data Agent.
- Satu panggilan hanya boleh satu jenis sumber.

**`search_docs`** untuk mencari isi dokumen. Tidak memakai LLM.

- Kalau judul dokumen sudah disebut, cari di dokumen itu saja.
- Kalau belum, cari dulu dokumen yang deskripsinya mirip, lalu cari di isinya.

## Batasan

- Maksimal **8 kali** pakai tool per pertanyaan.
- Kalau ada sumber di PLAN yang belum diambil, Orchestrator diingatkan satu kali.
- Hasil yang dikirim balik ke LLM dipotong (10 baris, 600 karakter per potongan dokumen) supaya hemat token. Answer Agent tetap menerima hasil lengkap.

## Penanganan error

| Kejadian | Yang dilakukan |
|---|---|
| PLAN gagal dibuat | Dicoba sekali lagi. Kalau tetap gagal, user dapat pesan error |
| Satu tool gagal | Dicatat gagal, langkah lain tetap jalan |
| Kode SQL/Python salah | Diperbaiki maksimal 2 kali |
| Kena batas pemakaian model | Dicoba ulang, kalau tetap gagal proses dihentikan |
| Loop berhenti di tengah | Hasil yang sudah ada tetap dipakai |

## Jumlah panggilan LLM

**1 (buat PLAN) + jumlah tool yang dipakai + 1 (menyatakan selesai)**

Setiap `query_data` menambah 1 panggilan lagi untuk menulis kode.

| Contoh | Total panggilan |
|---|---|
| 1 kali cari dokumen | 3 |
| 1 kali ambil data | 4 |
| 2 kali ambil data + 1 kali cari dokumen | 7 |

Angka bisa bertambah kalau ada yang diulang. Agent lain (misalnya Answer Agent) belum dihitung.


