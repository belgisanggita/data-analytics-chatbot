"""Launcher: jalankan aplikasi dengan `python app.py` dari root proyek."""
import subprocess
import sys

from app.config.properties_setup import PROJECT_ROOT, ConfigError, get_settings

try:
    port = get_settings().APP_PORT
except ConfigError:
    port = 8000

cmd = [sys.executable, "-m", "streamlit", "run", "app/ui/main.py",
       "--server.port", str(port), "--server.fileWatcherType", "none"]
try:
    sys.exit(subprocess.call(cmd, cwd=PROJECT_ROOT))
except KeyboardInterrupt:
    sys.exit(0)
