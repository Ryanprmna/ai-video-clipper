"""Konfigurasi path workspace, environment variable, dan preset style subtitle."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# API keys (dimuat dari file .env di root project)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# Struktur folder workspace (relatif terhadap root project)
WORKSPACE_DIR: Path = BASE_DIR / "workspace"
INPUT_DIR: Path = WORKSPACE_DIR / "input"
TEMP_DIR: Path = WORKSPACE_DIR / "temp"
OUTPUT_DIR: Path = WORKSPACE_DIR / "output"

# Konfigurasi ekstraksi audio untuk Groq API (batas maksimal 25 MB)
MAX_GROQ_AUDIO_SIZE_MB: int = 25
MAX_GROQ_AUDIO_SIZE_BYTES: int = MAX_GROQ_AUDIO_SIZE_MB * 1024 * 1024
DEFAULT_AUDIO_SAMPLE_RATE: int = 16000
DEFAULT_AUDIO_CHANNELS: int = 1
DEFAULT_AUDIO_BITRATE: str = "32k"

# Preset style subtitle (warna dalam format Hex #RRGGBB untuk Streamlit & konversi .ass)
SUBTITLE_PRESETS: dict[str, dict[str, str | int]] = {
    "Hormozi Yellow": {
        "font_name": "Arial Black",
        "font_size": 68,
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFD700",
        "outline_color": "#000000",
        "margin_v": 220,
    },
    "Neon Green": {
        "font_name": "Impact",
        "font_size": 68,
        "primary_color": "#FFFFFF",
        "highlight_color": "#39FF14",
        "outline_color": "#000000",
        "margin_v": 220,
    },
    "Clean White": {
        "font_name": "Segoe UI",
        "font_size": 62,
        "primary_color": "#D1D5DB",
        "highlight_color": "#FFFFFF",
        "outline_color": "#000000",
        "margin_v": 220,
    },
}


def ensure_workspace_dirs() -> None:
    """Memastikan seluruh folder workspace tersedia."""
    for directory in (WORKSPACE_DIR, INPUT_DIR, TEMP_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# Otomatis buat struktur folder workspace saat modul diimpor atau dijalankan
ensure_workspace_dirs()
