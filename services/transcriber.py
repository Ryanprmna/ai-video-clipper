"""Integrasi Groq API (whisper-large-v3-turbo) untuk transkripsi audio word-level."""

import json
import os
from pathlib import Path
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    GroqError,
    RateLimitError,
)

from config import (
    GROQ_API_KEY,
    MAX_GROQ_AUDIO_SIZE_BYTES,
    MAX_GROQ_AUDIO_SIZE_MB,
    TEMP_DIR,
    ensure_workspace_dirs,
)

GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"
PLACEHOLDER_GROQ_API_KEY: str = "isi-dengan-api-key-groq-kamu"


class TranscriptionError(RuntimeError):
    """Raised when Groq transcription or transcript cache handling fails."""


def _resolve_api_key() -> str:
    """Mengambil dan memvalidasi GROQ_API_KEY dari environment."""
    api_key = (os.getenv("GROQ_API_KEY") or GROQ_API_KEY).strip()
    if not api_key or api_key.lower() == PLACEHOLDER_GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY belum dikonfigurasi dengan benar. "
            "Isi GROQ_API_KEY yang valid di file .env pada root project."
        )
    return api_key


def _normalize_transcript_data(data: dict[str, Any]) -> dict[str, Any]:
    """Memastikan field utama transkrip selalu tersedia untuk modul hilir."""
    normalized = dict(data)
    normalized.setdefault("text", "")
    normalized.setdefault("words", [])
    normalized.setdefault("segments", [])
    return normalized


def _load_cached_transcript(cache_path: Path) -> dict[str, Any]:
    """Membaca hasil transkripsi dari file cache JSON."""
    try:
        raw_content = cache_path.read_text(encoding="utf-8")
        data = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise TranscriptionError(
            f"File cache transkrip rusak atau bukan JSON valid: {cache_path}. "
            "Hapus file tersebut atau jalankan ulang dengan force_refresh=True."
        ) from exc
    except OSError as exc:
        raise TranscriptionError(
            f"Gagal membaca file cache transkrip: {cache_path} ({exc})"
        ) from exc

    if not isinstance(data, dict):
        raise TranscriptionError(
            f"Format file cache transkrip tidak valid (harus berupa objek JSON): {cache_path}. "
            "Hapus file tersebut atau jalankan ulang dengan force_refresh=True."
        )

    return _normalize_transcript_data(data)


def transcribe_audio(
    audio_path: Path | str,
    cache_json_path: Path | str | None = None,
    *,
    language: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Mentranskripsi file audio via Groq API dengan word-level timestamps dan cache JSON.

    Args:
        audio_path: Path ke file audio (misalnya `.mp3` hasil `extract_audio`).
        cache_json_path: Path file cache JSON opsional. Jika None, disimpan ke
            `workspace/temp/<nama_audio>_transcript.json`.
        language: Kode bahasa ISO-639-1 opsional (misal `"id"`, `"en"`).
        force_refresh: Jika True, abaikan cache yang sudah ada dan panggil Groq API ulang.

    Returns:
        Dictionary hasil transkripsi `verbose_json` berisi minimal `text`, `words`,
        dan `segments`.

    Raises:
        FileNotFoundError: Jika file audio tidak ditemukan (saat cache belum tersedia).
        ValueError: Jika path bukan file, file audio kosong, cache bukan file, atau
            `GROQ_API_KEY` belum valid.
        TranscriptionError: Jika ukuran melebihi 25 MB, cache korup, atau Groq API gagal.
    """
    source_path = Path(audio_path)
    ensure_workspace_dirs()

    target_cache_path = (
        Path(cache_json_path)
        if cache_json_path is not None
        else TEMP_DIR / f"{source_path.stem}_transcript.json"
    )

    if not force_refresh and target_cache_path.exists():
        if not target_cache_path.is_file():
            raise ValueError(
                f"Path cache transkrip bukan sebuah file: {target_cache_path}"
            )
        return _load_cached_transcript(target_cache_path)

    if not source_path.exists():
        raise FileNotFoundError(f"File audio tidak ditemukan: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path audio bukan sebuah file: {source_path}")

    file_size_bytes = source_path.stat().st_size
    if file_size_bytes == 0:
        raise ValueError(f"File audio kosong (0 bytes): {source_path}")
    if file_size_bytes > MAX_GROQ_AUDIO_SIZE_BYTES:
        file_size_mb = file_size_bytes / (1024 * 1024)
        raise TranscriptionError(
            f"Ukuran file audio ({file_size_mb:.2f} MB) melebihi batas "
            f"{MAX_GROQ_AUDIO_SIZE_MB} MB untuk Groq API. "
            "Ekstrak ulang audio dengan bitrate '32k' atau potong durasi video terlebih dahulu."
        )

    api_key = _resolve_api_key()
    client = Groq(api_key=api_key)

    request_kwargs: dict[str, Any] = {
        "model": GROQ_WHISPER_MODEL,
        "response_format": "verbose_json",
        "timestamp_granularities": ["word", "segment"],
    }
    if language:
        request_kwargs["language"] = language

    try:
        with source_path.open("rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(source_path.name, audio_file),
                **request_kwargs,
            )
    except AuthenticationError as exc:
        raise TranscriptionError(
            "Autentikasi Groq API gagal. Periksa kembali GROQ_API_KEY di file .env."
        ) from exc
    except RateLimitError as exc:
        raise TranscriptionError(
            "Kuota atau rate limit Groq API tercapai. Tunggu beberapa saat lalu coba lagi."
        ) from exc
    except APITimeoutError as exc:
        raise TranscriptionError(
            "Permintaan ke Groq API timeout. Periksa koneksi internet dan coba lagi."
        ) from exc
    except APIConnectionError as exc:
        raise TranscriptionError(
            "Gagal terhubung ke Groq API. Periksa koneksi internet Anda."
        ) from exc
    except APIStatusError as exc:
        raise TranscriptionError(
            f"Groq API mengembalikan error (HTTP {exc.status_code}): {exc.message}"
        ) from exc
    except GroqError as exc:
        raise TranscriptionError(f"Terjadi kesalahan Groq SDK: {exc}") from exc
    except OSError as exc:
        raise TranscriptionError(
            f"Gagal membaca file audio '{source_path.name}': {exc}"
        ) from exc

    if hasattr(transcription, "model_dump"):
        raw_data = transcription.model_dump()
    elif isinstance(transcription, dict):
        raw_data = transcription
    else:
        raise TranscriptionError(
            f"Format respons Groq API tidak dikenali: {type(transcription).__name__}"
        )

    result_data = _normalize_transcript_data(raw_data)

    try:
        target_cache_path.parent.mkdir(parents=True, exist_ok=True)
        target_cache_path.write_text(
            json.dumps(result_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise TranscriptionError(
            f"Gagal menyimpan cache transkrip ke '{target_cache_path}': {exc}"
        ) from exc

    return result_data
