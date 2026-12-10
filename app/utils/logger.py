"""Logger ke file (logs/data_analytics.log) saja; terminal tidak dipakai untuk log aplikasi.

Jangan log credential, isi prompt lengkap, atau presigned URL.
"""
from __future__ import annotations

import logging
import warnings

from app.config.properties_setup import PROJECT_ROOT, ConfigError, get_settings

_ROOT_NAME = "data_analytics"
_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_configured = False


def _configure() -> None:
    global _configured
    if _configured:
        return
    try:
        cfg = get_settings()
        log_path, debug = cfg.LOG_PATH, cfg.DEBUG
    except ConfigError:     # config belum lengkap: tetap bisa log agar UI menampilkan pesan yang jelas
        log_path, debug = PROJECT_ROOT / "logs" / "data_analytics.log", False
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger(_ROOT_NAME)
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.propagate = False
    formatter = logging.Formatter(_FORMAT)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    # Noise file watcher Streamlit (traceback torchvision dari transformers) tidak perlu dicatat sama sekali.
    file_handler.addFilter(lambda r: not r.name.startswith("streamlit.watcher"))
    root.addHandler(file_handler)       # log aplikasi hanya ke file; terminal tetap bersih

    # Log milik Streamlit hanya ke file, tidak ke terminal.
    for name, lg in list(logging.root.manager.loggerDict.items()):
        if name.startswith("streamlit") and isinstance(lg, logging.Logger):
            lg.handlers = [file_handler]
            lg.propagate = False
    wl = logging.getLogger("streamlit.watcher.local_sources_watcher")      # mungkin belum ada saat loop di atas
    wl.handlers, wl.propagate = [file_handler], False
    # Retry 429 oleh SDK openai ("Retrying request ... in N seconds") dicatat ke file.
    oa = logging.getLogger("openai._base_client")
    oa.setLevel(logging.INFO)
    oa.handlers = [file_handler]
    oa.propagate = False
    # Peringatan tokenizer ("Token indices sequence length is longer than ...") tidak berguna di terminal.
    logging.getLogger("transformers").setLevel(logging.ERROR)
    # Peringatan serializer pydantic dari structured output langchain (include_raw) tidak berdampak pada hasil.
    warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
    _configured = True


def get_logger(name: str | None = None) -> logging.Logger:
    _configure()
    return logging.getLogger(f"{_ROOT_NAME}.{name}" if name else _ROOT_NAME)
