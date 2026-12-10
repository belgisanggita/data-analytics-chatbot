# History Summarizer Agent

File: [`history_summarizer_agent.py`](../app/agent/tools/history_summarizer_agent.py)

## Alur

```
User minta rangkuman percakapan
      │
Ada riwayat percakapan?
  ├─ TIDAK → balasan siap pakai (tanpa LLM)
  └─ YA    → LLM merangkum dari riwayat
```

## Tugas History Summarizer

Merangkum atau menjelaskan ulang percakapan, misalnya "rangkum obrolan kita".

Permintaan seperti "rangkum isi SOP refund" **tidak** masuk ke sini, karena itu pertanyaan tentang dokumen.

## Bahan yang dibaca

- Topic dan ringkasan jawaban dari percakapan sebelumnya.
- Sapaan, penolakan, dan pertanyaan balik tidak ikut.
- Maksimal 4000 token, diambil dari yang terbaru.

## Hal penting

- Memanggil LLM **1 kali**.
- Tidak mengambil data atau mencari dokumen.
- Tidak boleh menambah angka atau fakta di luar riwayat.
- Kalau gagal, user mendapat pesan untuk mencoba lagi.
