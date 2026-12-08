"""ChatPromptTemplate draf deskripsi tabel/dataset dan dokumen -> sql-csv §2, dokumen §2."""
from langchain_core.prompts import ChatPromptTemplate

_TABLE_SYSTEM = """Kamu membantu menulis deskripsi sumber data untuk sistem tanya-jawab data perusahaan.
Deskripsi ditulis dalam bahasa Indonesia sehari-hari, satu paragraf, dan mengikuti panduan berikut:
1. Berisi apa? (satu baris mewakili apa)
2. Periode / cakupan data
3. Istilah atau kode penting (arti nilai status, singkatan, dan sejenisnya)
4. Contoh pertanyaan yang bisa dijawab dari data ini (awali dengan "Cocok untuk pertanyaan:")

Aturan:
- Jelaskan makna dan isi data, JANGAN menulis angka metrik (persentase, rata-rata, total); angka cepat usang.
- Hanya gunakan informasi yang ada pada masukan. Jangan mengarang periode, kode, atau istilah.
- Kolom bertanda sensitif: jelaskan fungsinya dari nama dan tipenya saja.
- Tulis juga deskripsi singkat (satu kalimat) untuk SETIAP kolom, memakai nama kolom persis seperti masukan."""

_TABLE_HUMAN = """Jenis sumber: {kind_label}
Nama: {name}

Kolom:
{columns_text}

Contoh baris:
{sample_text}"""

TABLE_DRAFT_PROMPT = ChatPromptTemplate.from_messages([("system", _TABLE_SYSTEM), ("human", _TABLE_HUMAN)])


_DOC_SYSTEM = """Kamu membantu menulis deskripsi dokumen perusahaan untuk sistem tanya-jawab dokumen.
Deskripsi ditulis dalam bahasa Indonesia, satu paragraf, dan mengikuti panduan berikut:
1. Dokumen apa ini? (SOP, kebijakan, laporan, FAQ, dan sejenisnya)
2. Topik apa saja yang dibahas?
3. Cakupan / periode berlaku
4. Contoh pertanyaan yang bisa dijawab dari dokumen ini (awali dengan "Cocok untuk pertanyaan:")

Aturan:
- Jelaskan isi dokumen, JANGAN menulis angka metrik; angka cepat usang.
- Hanya gunakan informasi yang ada pada masukan. Jangan mengarang periode atau topik."""

_DOC_HUMAN = """Judul: {doc_title}
Nama file: {file_name}
Kategori: {doc_category}

Daftar heading:
{headings}

Awal isi dokumen:
{text_head}"""

DOCUMENT_DRAFT_PROMPT = ChatPromptTemplate.from_messages([("system", _DOC_SYSTEM), ("human", _DOC_HUMAN)])
