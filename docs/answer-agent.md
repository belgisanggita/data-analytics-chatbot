# Answer Agent

File: [`answer_agent.py`](../app/agent/tools/answer_agent.py)

## Alur

```
Hasil dari Orchestrator
      │
LLM menulis jawaban
      │
Aplikasi mengecek semua angka
  ├─ COCOK       → jawaban ditampilkan
  └─ TIDAK COCOK → LLM menulis ulang 1 kali
                   (kalau masih tidak cocok, ditampilkan dengan peringatan)
```

## Tugas Answer Agent

Menyusun jawaban akhir untuk user dari hasil yang sudah dikumpulkan. Ia tidak mengambil data sendiri.

## Isi jawaban

| Bagian | Isinya |
|---|---|
| `answer` | Jawaban utama |
| `insights` | Temuan singkat |
| `calculations` | Rumus untuk angka turunan (selisih, persentase, dll.) |
| `evidence` | Sumber yang dipakai |
| `limitations` | Keterbatasan jawaban |
| `pending` | Pertanyaan lanjutan atau tawaran ke user |

## Aturan menjawab

- Hanya memakai informasi dari hasil yang dikumpulkan. Tidak boleh mengarang.
- Bahasa Indonesia yang mudah dipahami orang non-teknis.
- Kalau data belum lengkap atau tidak ada, harus dikatakan.
- Diakhiri satu pertanyaan lanjutan.

## Pengecekan angka

LLM tidak dipercaya untuk berhitung. Aplikasi menghitung ulang setiap rumus, lalu memastikan semua angka di jawaban berasal dari data.

Sumber yang tidak pernah diambil juga dibuang dari `evidence`.

## Jumlah panggilan LLM

**1 kali**, atau **2 kali** kalau ada angka yang tidak cocok.

Kalau jawaban gagal dibuat, user melihat hasil mentah dari sumber.
