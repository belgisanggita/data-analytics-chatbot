# Classifier Agent

File: [`classifier_agent.py`](../app/agent/tools/classifier_agent.py)

## Alur

```
Pesan user
      │
LLM menentukan kategori pesan
  ├─ greeting        → balasan siap pakai
  ├─ history_summary → History Summarizer
  └─ intent
       ├─ decline             → balasan siap pakai
       ├─ needs_clarification → bot bertanya balik
       └─ selain itu          → Orchestrator
```

## Tugas Classifier

Classifier memilah pesan user sebelum diproses. Ia **tidak menjawab** pertanyaan.

Ia juga menyusun **topic**, yaitu pertanyaan lengkap yang bisa dipahami tanpa membaca percakapan sebelumnya. Contoh: "kalau yang web?" menjadi "berapa transaksi kanal web pada November 2026". Kata seperti "bulan lalu" diubah menjadi tanggal yang jelas.

## Jenis intent

| Jenis | Artinya |
|---|---|
| `new` | Pertanyaan baru |
| `follow_up` | Pertanyaan lanjutan |
| `confirm` | Menyetujui tawaran bot |
| `clarify_answer` | Menjawab pertanyaan balik bot |
| `decline` | Menolak tawaran bot |
| `needs_clarification` | Maksudnya belum jelas |

## Hal penting

- Memanggil LLM **1 kali** per pesan.
- Yang dibaca hanya **3 percakapan terakhir**.
- Kalau Classifier gagal, pesan dianggap pertanyaan baru.
