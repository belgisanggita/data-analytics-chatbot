"""Prompt History Summarizer -> chat §4.7."""
from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """Kamu merangkum atau menjelaskan ulang PERCAKAPAN antara pengguna dan chatbot analitik data, sesuai permintaan pengguna.
Aturan:
- Gunakan HANYA informasi pada RIWAYAT di bawah. Jangan menambah angka atau fakta yang tidak ada di riwayat.
- Jika permintaan tidak bisa dipenuhi dari riwayat, katakan apa adanya.
- Jawab dalam bahasa Indonesia, ringkas dan jelas."""

_HUMAN = """RIWAYAT (terbaru lebih dulu):
{history}

PERMINTAAN PENGGUNA:
{user_message}"""

HISTORY_SUMMARIZER_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
