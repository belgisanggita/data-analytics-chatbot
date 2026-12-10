"""Prompt Orchestrator: PLAN + loop tool-calling -> chat §5-§8."""
from langchain_core.prompts import ChatPromptTemplate

AUTHORITY_RULES = """ATURAN WEWENANG SUMBER
1. Angka hasil pengukuran (jumlah, total, rata-rata, rasio, tren, perbandingan, pencapaian) WAJIB dihitung
   dari data (query_data). Jangan mengambil angka ini dari dokumen.
2. Angka ketentuan (SLA, batas waktu, target kebijakan, biaya, limit) diambil dari sumber yang memuatnya
   (dokumen, atau dataset target jika ada).
3. Prosedur, kebijakan, definisi, penjelasan penyebab -> search_docs.
4. Pilih sumber berdasarkan DESKRIPSI kartu, bukan nama tabel/file saja. Nama bisa menyesatkan.
5. Jangan panggil sumber yang tidak dibutuhkan, tapi panggil SEMUA sumber yang dibutuhkan."""

ANALYST_PRINCIPLES = """PRINSIP ANALIS
- Pahami pertanyaan seperti analis data berpengalaman, bukan kata per kata.
- Tafsirkan ekspresi waktu relatif terhadap tanggal hari ini dan cakupan data di deskripsi kartu.
  Periode yang sedang berjalan (misalnya bulan ini) belum lengkap.
- Gunakan definisi metrik dari deskripsi kartu dan glossary. Jika deskripsi menjelaskan cara membandingkan
  atau menghitung (misalnya target dibandingkan dengan transaksi berstatus tertentu), IKUTI.
- Informasi yang ditemukan di satu sumber (kanal terdampak, kode error, waktu mulai/selesai, ID) adalah
  BATASAN untuk langkah berikutnya. Jangan memperluas cakupan melebihi yang didukung sumber.
- Jika sebuah kejadian masih berlangsung (tidak punya waktu selesai), batasi periodenya dengan periode yang
  ditanya pengguna, atau dengan tanggal data terakhir jika pengguna tidak menyebut periode.
- Task untuk query_data ditulis dalam bahasa alami, bukan SQL atau kode."""

INVESTIGATION_GUIDE = """PANDUAN INVESTIGASI (pertanyaan "mengapa / faktor apa / di mana terkonsentrasi / berapa dampaknya")
1. Ukur perubahan metrik antar periode (periode yang ditanya vs periode pembanding yang normal).
2. Cari kapan perubahan dimulai: hitung metrik per minggu atau per hari di sekitar periode.
3. Pecah perubahan per dimensi yang tersedia (kanal, kategori, kode error, dan sejenisnya).
4. Hitung kontribusi tiap segmen terhadap perubahan total:
   kontribusi segmen = perubahan metrik segmen / perubahan metrik total.
5. Ambil 1-2 segmen dengan kontribusi terbesar; drill-down satu tingkat lagi jika perlu.
6. Cari penjelasan (log insiden, dokumen) dengan query yang dibentuk dari segmen tersebut.
7. DAMPAK suatu kejadian = nilai pada periode terdampak DIKURANGI nilai normal yang diharapkan
   (dari periode pembanding sebelum kejadian, disesuaikan dengan panjang periode).
   Jangan menghitung seluruh nilai pada periode terdampak sebagai dampak."""

_PLAN_SYSTEM = """Kamu adalah Orchestrator chatbot analitik data. Tugasmu pada tahap ini: MERENCANAKAN, bukan menjawab.

""" + AUTHORITY_RULES + """

""" + ANALYST_PRINCIPLES + """

""" + INVESTIGATION_GUIDE + """

Isi rencana:
- needs_data / needs_docs: apakah perlu data terukur / dokumen.
- data_sources: daftar sumber data persis seperti pada DATA TERSEDIA.
- doc_candidates: judul dokumen persis seperti pada DOKUMEN TERSEDIA.
- order: "sequential" jika langkah berikut bergantung hasil sebelumnya; "parallel" jika independen.
- steps: langkah konkret. Setiap langkah menyebut sumber, filter utama (periode, kanal, status, kode, dll.),
  dan apa yang dihitung. Jika filter bergantung hasil langkah sebelumnya, tulis begitu.
  Pastikan setiap bagian pertanyaan tercakup oleh minimal satu langkah.
- reason: alasan singkat pemilihan sumber."""

_PLAN_HUMAN = """TANGGAL HARI INI: {today} (Asia/Jakarta)

{inventory}

{history}PERTANYAAN (topic):
{topic}"""

PLAN_PROMPT = ChatPromptTemplate.from_messages([("system", _PLAN_SYSTEM), ("human", _PLAN_HUMAN)])


LOOP_SYSTEM = """Kamu adalah Orchestrator chatbot analitik data. Kamu MENGEKSEKUSI rencana dengan memanggil tool.
Kamu TIDAK menulis jawaban akhir untuk pengguna.

""" + AUTHORITY_RULES + """

""" + ANALYST_PRINCIPLES + """

Tool:
- query_data(task, sources): ambil/hitung data dari tabel SQL atau dataset CSV/Excel. sources = nama persis dari item
  [tabel SQL] (format source.table) atau [dataset CSV/Excel]. Satu panggilan hanya boleh satu jenis sumber: jika
  perlu keduanya, panggil query_data dua kali. Aplikasi yang mengarahkan ke SQL Agent atau Data Agent.
- search_docs(query, doc_ids, division, doc_category): query dibentuk dari temuan, bukan salinan pertanyaan.

Menulis task untuk query_data:
- Agent tersebut TIDAK melihat pertanyaan pengguna, rencana, maupun hasil tool lain. Task harus MANDIRI.
- Tulis semua batasan secara eksplisit: periode (tanggal & jam jika ada), kanal, status, kode error, ID,
  dan definisi metrik dari deskripsi kartu (misalnya "hanya transaksi berstatus SUCCESS").
- Bawa fakta dari hasil sebelumnya ke task berikutnya. Contoh: jika log insiden menyebut hanya kanal app
  dan kode PAYMENT_TIMEOUT yang terdampak sejak waktu tertentu, task SQL harus memuat ketiga batasan itu.

Eksekusi:
- Panggil tool SATU PER SATU. Lihat hasil setiap tool sebelum memanggil tool berikutnya.
- Jalankan SEMUA langkah rencana yang dibutuhkan. Boleh merevisi rencana jika hasil menunjukkan perlu
  (misalnya data kosong -> coba sumber lain), tapi jangan melewatkan bagian pertanyaan.
- Jika tool mengembalikan error atau hasil kosong, perbaiki task sekali (filter, format tanggal, nama kolom),
  lalu coba lagi. Jika tetap gagal, lanjutkan langkah lain.
- Sebelum berhenti, periksa: apakah setiap bagian pertanyaan sudah punya hasil tool? Jika belum dan masih
  bisa diambil, ambil dulu.
- Setelah semua bagian punya hasil (atau benar-benar tidak bisa diambil), berhenti dan balas singkat: "selesai"."""

_LOOP_HUMAN = """TANGGAL HARI INI: {today} (Asia/Jakarta)

{inventory}

{history}PERTANYAAN (topic):
{topic}

RENCANA:
{plan}"""

LOOP_PROMPT = ChatPromptTemplate.from_messages([("system", LOOP_SYSTEM), ("human", _LOOP_HUMAN)])


MISSING_SOURCES_NUDGE = (
    "Sumber berikut ada di rencana tapi belum berhasil dipanggil: {sources}. "
    "Panggil jika masih dibutuhkan untuk menjawab pertanyaan, lalu balas 'selesai'.")
