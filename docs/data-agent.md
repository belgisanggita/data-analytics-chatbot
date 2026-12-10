# Data Agent

File: [`data_agent.py`](../app/agent/tools/data_agent.py) · Perulangan: [`codegen.py`](../app/agent/tools/codegen.py)

## Alur

```
Tugas dari Orchestrator
      │
Cek dan unduh dataset ─── gagal ──→ error (tanpa memanggil LLM)
      │
┌─→ LLM menulis kode Python (pandas)
│         │
│   Kode diperiksa, lalu dijalankan di proses terpisah
│     ├─ BERHASIL → hasil dikirim ke Orchestrator (selesai)
│     └─ GAGAL    → pesan error dikirim ke LLM
│                         │
└──── percobaan masih < 3 ┘
                          │
                  sudah 3 kali → error
```

## Tugas Data Agent

Mengolah data dari file CSV atau Excel. Cara kerjanya sama dengan SQL Agent, bedanya yang ditulis adalah kode Python. Ia tidak melihat pertanyaan asli user.

## Maksimal iterasi

**Maksimal 3 percobaan** per tugas: 1 percobaan awal + 2 kali perbaikan (`AGENT_MAX_RETRY = 2`).

| Percobaan | Yang dikirim ke LLM | Kalau gagal |
|---|---|---|
| 1 | Tugas, deskripsi dataset, glossary | Lanjut ke percobaan 2 |
| 2 | Isi percobaan 1 + kode yang gagal + pesan error | Lanjut ke percobaan 3 |
| 3 | Isi percobaan 2 + kode yang gagal + pesan error | Berhenti, status `error` |

Begitu satu percobaan berhasil, perulangan langsung berhenti.

### Penyebab percobaan diulang

- LLM tidak membalas dalam bentuk blok kode.
- Kode memakai perintah yang dilarang.
- Kode error saat dijalankan, misalnya salah nama kolom.
- Kode berjalan lebih dari 30 detik.
- Hasil lebih dari 100 KB atau tidak bisa dibaca.

### Tidak diulang

- **Hasil kosong.** Dianggap berhasil dengan status `empty`. Orchestrator yang boleh mencoba lagi dengan tugas yang diperbaiki.
- **Dataset tidak ada atau tidak bisa diunduh.** Langsung `error`.
- **Layanan model error.** Langsung berhenti. Permintaan ke model sendiri sudah dicoba ulang otomatis sampai 3 kali, dan itu tidak dihitung sebagai percobaan.

### Batas per pertanyaan user

Orchestrator boleh memakai tool maksimal **8 kali** per pertanyaan. Kalau semuanya ke Data Agent dan semuanya butuh 3 percobaan, paling banyak **24 panggilan LLM** dari Data Agent.

## Bahan yang diterima LLM

- Tugas dari Orchestrator.
- Deskripsi dataset dan kolomnya: tipe, nilai yang ada, rentang, dan contoh baris.
- Glossary dan tanggal hari ini.

## Pengaman kode

- Kode dijalankan di proses terpisah, tanpa password atau kunci akses.
- Perintah seperti membuka file, menjalankan program lain, `eval`, dan `exec` ditolak.
- Waktu jalan maksimal **30 detik**, hasil maksimal **100 KB**.
- Catatan: proses tersebut **masih bisa mengakses jaringan**.

## Hasil

| Batas | Jumlah baris |
|---|---|
| Diterima Orchestrator dan Answer Agent (hasil berbentuk tabel) | maksimal 50 |
| Dilihat LLM Orchestrator saat memilih langkah berikutnya | maksimal 10 |

Status hasil: `ok` (ada data), `empty` (kosong), atau `error`.
