"""Wrapper FFmpeg untuk ekstraksi audio ringan yang kompatibel dengan Windows."""

import shutil
import subprocess
from pathlib import Path

from config import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_AUDIO_CHANNELS,
    DEFAULT_AUDIO_SAMPLE_RATE,
    MAX_GROQ_AUDIO_SIZE_BYTES,
    MAX_GROQ_AUDIO_SIZE_MB,
    TEMP_DIR,
    ensure_workspace_dirs,
)

ALLOWED_AUDIO_BITRATES: frozenset[str] = frozenset({"32k", "48k"})


class MediaProcessingError(RuntimeError):
    """Raised when FFmpeg fails to extract or validate media output."""


def _format_stderr_tail(stderr: str, max_lines: int = 6) -> str:
    """Mengambil beberapa baris terakhir stderr FFmpeg agar pesan error ringkas."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return "Tidak ada detail error dari FFmpeg."
    return "\n".join(lines[-max_lines:])


def extract_audio(
    video_path: Path | str,
    output_audio_path: Path | None = None,
    bitrate: str = DEFAULT_AUDIO_BITRATE,
) -> Path:
    """Mengekstrak audio dari file video ke format .mp3 mono 16kHz (32k/48k).

    Args:
        video_path: Path ke file video sumber.
        output_audio_path: Path tujuan opsional. Jika None, disimpan ke
            `workspace/temp/<nama_video>.mp3`.
        bitrate: Bitrate audio target (`"32k"` atau `"48k"`).

    Returns:
        Path ke file `.mp3` hasil ekstraksi.

    Raises:
        FileNotFoundError: Jika file video tidak ditemukan atau FFmpeg tidak ada di PATH.
        ValueError: Jika `video_path` bukan file atau `bitrate` tidak didukung.
        MediaProcessingError: Jika FFmpeg gagal, output kosong, atau ukuran melebihi 25 MB.
    """
    source_path = Path(video_path)
    if not source_path.exists():
        raise FileNotFoundError(f"File video tidak ditemukan: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path sumber bukan sebuah file: {source_path}")

    if bitrate not in ALLOWED_AUDIO_BITRATES:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_BITRATES))
        raise ValueError(
            f"Bitrate '{bitrate}' tidak didukung. Gunakan salah satu dari: {allowed}."
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "FFmpeg tidak ditemukan di PATH sistem. "
            "Pastikan FFmpeg sudah terinstal dan ditambahkan ke Environment Variables Windows."
        )

    ensure_workspace_dirs()
    target_path = (
        Path(output_audio_path)
        if output_audio_path is not None
        else TEMP_DIR / f"{source_path.stem}.mp3"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    command: list[str] = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        str(DEFAULT_AUDIO_CHANNELS),
        "-ar",
        str(DEFAULT_AUDIO_SAMPLE_RATE),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(target_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise MediaProcessingError(
            f"Gagal menjalankan FFmpeg untuk '{source_path.name}': {exc}"
        ) from exc

    if result.returncode != 0:
        target_path.unlink(missing_ok=True)
        stderr_tail = _format_stderr_tail(result.stderr)
        hint = ""
        lower_stderr = result.stderr.lower()
        if "does not contain any stream" in lower_stderr or "output file #0 does not contain" in lower_stderr:
            hint = " Pastikan file video memiliki track audio."
        raise MediaProcessingError(
            f"FFmpeg gagal mengekstrak audio dari '{source_path.name}' "
            f"(exit code {result.returncode}).{hint}\nDetail:\n{stderr_tail}"
        )

    if not target_path.exists() or target_path.stat().st_size == 0:
        target_path.unlink(missing_ok=True)
        raise MediaProcessingError(
            f"File audio hasil ekstraksi kosong atau tidak terbuat: {target_path}"
        )

    file_size_bytes = target_path.stat().st_size
    if file_size_bytes > MAX_GROQ_AUDIO_SIZE_BYTES:
        file_size_mb = file_size_bytes / (1024 * 1024)
        raise MediaProcessingError(
            f"Ukuran file audio ({file_size_mb:.2f} MB) melebihi batas "
            f"{MAX_GROQ_AUDIO_SIZE_MB} MB untuk Groq API. "
            "Coba gunakan bitrate '32k' atau potong durasi video terlebih dahulu."
        )

    return target_path
