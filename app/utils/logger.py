"""Logger ke file (logs/data_analytics.log) + console.

Jangan log credential, isi prompt lengkap, atau presigned URL.
"""
from __future__ import annotations

import logging
import sys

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
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    # Log milik Streamlit (mis. noise file watcher) hanya ke file, tidak ke terminal.
    for name, lg in list(logging.root.manager.loggerDict.items()):
        if name.startswith("streamlit") and isinstance(lg, logging.Logger):
            lg.handlers = [file_handler]
            lg.propagate = False
    _configured = True


def get_logger(name: str | None = None) -> logging.Logger:
    _configure()
    return logging.getLogger(f"{_ROOT_NAME}.{name}" if name else _ROOT_NAME)
