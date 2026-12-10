# SQL Agent

File: [`sql_agent.py`](../app/agent/tools/sql_agent.py) · Perulangan: [`codegen.py`](../app/agent/tools/codegen.py)

## Alur

```
Tugas dari Orchestrator
      │
Cek sumber dan tabel ──── tidak valid ──→ error (tanpa memanggil LLM)
      │
┌─→ LLM menulis 1 query SQL
│         │
│   Query diperiksa, lalu dijalankan di MySQL
│     ├─ BERHASIL → hasil dikirim ke Orchestrator (selesai)
│     └─ GAGAL    → pesan error dikirim ke LLM
│                         │
└──── percobaan masih < 3 ┘
                          │
                  sudah 3 kali → error
```

## Tugas SQL Agent

Mengambil dan menghitung data dari tabel database. Ia hanya mengerjakan tugas yang diberikan Orchestrator dan tidak melihat pertanyaan asli user.

## Maksimal iterasi

**Maksimal 3 percobaan** per tugas: 1 percobaan awal + 2 kali perbaikan (`AGENT_MAX_RETRY = 2`).

| Percobaan | Yang dikirim ke LLM | Kalau gagal |
|---|---|---|
| 1 | Tugas, deskripsi tabel, glossary | Lanjut ke percobaan 2 |
| 2 | Isi percobaan 1 + query yang gagal + pesan error | Lanjut ke percobaan 3 |
| 3 | Isi percobaan 2 + query yang gagal + pesan error | Berhenti, status `error` |

Begitu satu percobaan berhasil, perulangan langsung berhenti.

### Penyebab percobaan diulang

- LLM tidak membalas dalam bentuk blok kode.
- Query ditolak pemeriksaan.
- Query error saat dijalankan, misalnya salah nama kolom atau melebihi 15 detik.

### Tidak diulang

- **Hasil kosong.** Dianggap berhasil dengan status `empty`. Orchestrator yang boleh mencoba lagi dengan tugas yang diperbaiki.
- **Sumber atau tabel tidak ada, atau database tidak bisa diakses.** Langsung `error`.
- **Layanan model error.** Langsung berhenti. Permintaan ke model sendiri sudah dicoba ulang otomatis sampai 3 kali, dan itu tidak dihitung sebagai percobaan.

### Batas per pertanyaan user

Orchestrator boleh memakai tool maksimal **8 kali** per pertanyaan. Kalau semuanya ke SQL Agent dan semuanya butuh 3 percobaan, paling banyak **24 panggilan LLM** dari SQL Agent.

## Bahan yang diterima LLM

- Tugas dari Orchestrator.
- Deskripsi tabel dan kolomnya: tipe, nilai yang ada, rentang, relasi antar tabel, dan contoh baris.
- Glossary dan tanggal hari ini.

## Pengaman query

- Hanya boleh `SELECT` (termasuk `WITH ... SELECT`).
- Hanya boleh satu query.
- Hanya boleh memakai tabel yang diminta.
- Fungsi `SLEEP`, `BENCHMARK`, `LOAD_FILE`, dan penulisan ke file ditolak.
- Waktu jalan maksimal **15 detik**.
- Akun database **disarankan hanya punya akses baca**. Kalau punya akses tulis, aplikasi hanya memberi peringatan.

## Hasil

| Batas | Jumlah baris |
|---|---|
| Diambil dari database | maksimal 1000 |
| Diterima Orchestrator dan Answer Agent | maksimal 50 |
| Dilihat LLM Orchestrator saat memilih langkah berikutnya | maksimal 10 |

Status hasil: `ok` (ada data), `empty` (kosong), atau `error`.

Hasil diambil langsung dari database, bukan dari tulisan LLM.
