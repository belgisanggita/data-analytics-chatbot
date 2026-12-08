"""Balasan hardcode -> chat §4.6. Tidak dibuat oleh LLM."""

GREETING_GENERAL = "Halo! Saya bisa membantu menganalisis data transaksi dan mencari informasi di dokumen perusahaan. Ada yang ingin ditanyakan?"
GREETING_MORNING = "Selamat pagi! Ada data atau dokumen yang ingin Anda telusuri hari ini?"
GREETING_AFTERNOON = "Selamat siang! Ada yang bisa saya bantu analisis?"
GREETING_EVENING = "Selamat sore! Ada yang ingin ditanyakan?"
GREETING_NIGHT = "Selamat malam! Ada yang bisa saya bantu?"
THANKS = "Sama-sama! Jika ada pertanyaan lain, silakan tanyakan."
GOODBYE = "Sampai jumpa! Silakan kembali jika ada pertanyaan lain."
DECLINE = "Baik. Ada hal lain yang ingin ditanyakan?"
NO_HISTORY = "Belum ada percakapan yang bisa dirangkum. Silakan ajukan pertanyaan terlebih dahulu."

REPLIES: dict[str, str] = {
    "GREETING_GENERAL": GREETING_GENERAL,
    "GREETING_MORNING": GREETING_MORNING,
    "GREETING_AFTERNOON": GREETING_AFTERNOON,
    "GREETING_EVENING": GREETING_EVENING,
    "GREETING_NIGHT": GREETING_NIGHT,
    "THANKS": THANKS,
    "GOODBYE": GOODBYE,
    "DECLINE": DECLINE,
    "NO_HISTORY": NO_HISTORY,
}

GREETING_TYPE_TO_KEY: dict[str, str] = {
    "salam_pagi": "GREETING_MORNING",
    "salam_siang": "GREETING_AFTERNOON",
    "salam_sore": "GREETING_EVENING",
    "salam_malam": "GREETING_NIGHT",
    "salam_umum": "GREETING_GENERAL",
    "terima_kasih": "THANKS",
    "perpisahan": "GOODBYE",
}


def reply_for(key: str) -> str:
    return REPLIES[key]


def reply_key_for_greeting(greeting_type: str | None) -> str:
    return GREETING_TYPE_TO_KEY.get(greeting_type or "", "GREETING_GENERAL")
