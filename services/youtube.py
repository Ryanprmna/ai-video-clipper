"""Integrasi yt-dlp untuk YouTube Smart Input (metadata, audio ringan, & batch segmen klip)."""

import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yt_dlp
from yt_dlp.utils import DownloadError, ExtractorError, download_range_func

from config import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_AUDIO_CHANNELS,
    DEFAULT_AUDIO_SAMPLE_RATE,
    MAX_GROQ_AUDIO_SIZE_BYTES,
    MAX_GROQ_AUDIO_SIZE_MB,
    TEMP_DIR,
    ensure_workspace_dirs,
)

logger = logging.getLogger(__name__)

ALLOWED_AUDIO_BITRATES: frozenset[str] = frozenset({"32k", "48k"})
YOUTUBE_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)
DEFAULT_MAX_VIDEO_HEIGHT: int = 1080
_VIDEO_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{6,20}$")
_ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-9;]*m")
_NON_RETRYABLE_ERROR_MARKERS: tuple[str, ...] = (
    "private video",
    "members-only",
    "join this channel",
    "sign in to confirm",
    "not a bot",
    "age-restricted",
    "video unavailable",
    "has been removed",
    "does not exist",
    "is live",
    "premieres in",
    "live event will begin",
)


class YouTubeDownloadError(RuntimeError):
    """Raised when YouTube metadata extraction, download, or FFmpeg conversion fails."""


def extract_youtube_id(url: str) -> str | None:
    """Mengekstrak ID video YouTube dari berbagai format URL yang umum."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None

    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: str | None = None

    if host in {"youtu.be", "www.youtu.be"}:
        if path_parts:
            video_id = path_parts[0]
    elif parsed.path == "/watch" or (not path_parts and parsed.query):
        params = parse_qs(parsed.query)
        values = params.get("v")
        if values:
            video_id = values[0]
    elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed", "v"}:
        video_id = path_parts[1]

    if video_id and _VIDEO_ID_PATTERN.match(video_id):
        return video_id
    return None


def validate_youtube_url(url: str) -> str:
    """Memvalidasi URL YouTube dan mengembalikan versi bersihnya."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Link YouTube tidak boleh kosong.")
    cleaned = url.strip()
    if extract_youtube_id(cleaned) is None:
        raise ValueError(
            "Link YouTube tidak valid. Gunakan format URL seperti "
            "'https://www.youtube.com/watch?v=VIDEO_ID' atau 'https://youtu.be/VIDEO_ID'."
        )
    return cleaned


def _resolve_cookies_file(cookies_file: Path | str | None = None) -> Path | None:
    """Memvalidasi path file cookies.txt opsional (parameter atau env YOUTUBE_COOKIES_FILE)."""
    raw = str(cookies_file).strip() if cookies_file is not None else os.getenv("YOUTUBE_COOKIES_FILE", "").strip()
    if not raw:
        return None
    cleaned = raw.strip('"').strip("'")
    if not cleaned:
        return None
    path = Path(cleaned)
    if not path.exists():
        raise FileNotFoundError(f"File cookies YouTube tidak ditemukan: {path}")
    if not path.is_file():
        raise ValueError(f"Path cookies YouTube bukan sebuah file: {path}")
    return path


def _ensure_ffmpeg() -> str:
    """Memastikan binary ffmpeg tersedia di PATH sistem Windows."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "FFmpeg tidak ditemukan di PATH sistem. "
            "Pastikan FFmpeg sudah terinstal dan ditambahkan ke Environment Variables Windows."
        )
    return ffmpeg_bin


def _sanitize_stem(name: str, fallback: str = "segment") -> str:
    """Membersihkan nama file output agar aman di Windows."""
    raw = str(name).strip()
    for ext in (".mp4", ".mkv", ".webm", ".mp3"):
        if raw.lower().endswith(ext):
            raw = raw[: -len(ext)]
            break
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")
    cleaned = cleaned[:60].strip("_")
    return cleaned or fallback


def _strip_ansi(text: str) -> str:
    """Menghapus kode warna ANSI terminal agar pesan error bersih di UI."""
    return _ANSI_ESCAPE_PATTERN.sub("", text).strip()


def _is_non_retryable_ytdlp_error(exc: Exception) -> bool:
    """Menentukan apakah error yt-dlp bersifat permanen atau pembatasan anti-bot."""
    lower = _strip_ansi(str(exc)).lower()
    return any(marker in lower for marker in _NON_RETRYABLE_ERROR_MARKERS)


def _format_stderr_tail(stderr: str, max_lines: int = 6) -> str:
    """Mengambil beberapa baris terakhir stderr FFmpeg agar pesan error ringkas."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return "Tidak ada detail error dari FFmpeg."
    return "\n".join(lines[-max_lines:])


def _translate_ytdlp_error(exc: Exception, action: str) -> str:
    """Menerjemahkan pesan error umum yt-dlp ke Bahasa Indonesia yang mudah dipahami."""
    raw_msg = _strip_ansi(str(exc))
    lower = raw_msg.lower()

    if "private video" in lower:
        return f"Gagal {action}: video YouTube bersifat private dan tidak bisa diakses."
    if "members-only" in lower or "join this channel" in lower:
        return f"Gagal {action}: video khusus member channel (members-only)."
    if "sign in to confirm your age" in lower or "age-restricted" in lower:
        return f"Gagal {action}: video dibatasi usia dan memerlukan login akun YouTube."
    if "not a bot" in lower or "sign in to confirm" in lower:
        return (
            f"Gagal {action}: YouTube membatasi permintaan sementara "
            "('Sign in to confirm you're not a bot'). Tunggu beberapa menit, "
            "atau masukkan path file cookies.txt akun Anda di pengaturan YouTube."
        )
    if "video unavailable" in lower or "has been removed" in lower or "does not exist" in lower:
        return f"Gagal {action}: video tidak tersedia, telah dihapus, atau link salah."
    if "premieres in" in lower or "is live" in lower or "live event will begin" in lower:
        return f"Gagal {action}: video sedang live/premiere dan belum selesai."
    if "3436169992" in lower or "http error 403" in lower or "403 forbidden" in lower or ("403" in lower and "ffmpeg" in lower):
        return (
            f"Gagal {action}: YouTube menolak akses stream sementara (HTTP 403 / FFmpeg 3436169992). "
            "Coba ulangi beberapa saat lagi atau gunakan cookies.txt."
        )
    if "ffmpeg" in lower:
        return f"Gagal {action}: FFmpeg bermasalah saat memproses media. Detail: {raw_msg}"
    if any(tok in lower for tok in ("timed out", "connection", "getaddrinfo", "network", "unreachable")):
        return f"Gagal {action}: gangguan koneksi internet ke YouTube. Coba lagi beberapa saat lagi."

    return f"Gagal {action}: {raw_msg}"


def _build_segment_strategies(max_height: int) -> list[tuple[str, float, dict[str, Any]]]:
    """Menyusun maksimal 2 strategi tenang berbasis default client yt-dlp."""
    return [
        (
            f"mp4+m4a <={max_height}p",
            3.0,
            {
                "format": (
                    f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
                    f"bestvideo[height<={max_height}]+bestaudio/best"
                ),
            },
        ),
        (
            f"any-codec <={max_height}p",
            0.0,
            {
                "format": f"bv*[height<={max_height}]+ba/b",
            },
        ),
    ]


def _pick_primary_error(attempt_errors: list[tuple[str, Exception]]) -> Exception:
    """Memilih error paling informatif dari percobaan unduhan."""
    for _, err in attempt_errors:
        low = _strip_ansi(str(err)).lower()
        if "not a bot" in low or "sign in to confirm" in low:
            return err
    for _, err in attempt_errors:
        low = _strip_ansi(str(err)).lower()
        if "3436169992" in low or "http error 403" in low or "403 forbidden" in low or ("403" in low and "ffmpeg" in low):
            return err
    return attempt_errors[-1][1]


def get_video_info(
    url: str,
    *,
    cookies_file: Path | str | None = None,
) -> dict[str, Any]:
    """Mengambil metadata dasar video YouTube tanpa mengunduh file video."""
    cleaned_url = validate_youtube_url(url)
    resolved_cookies = _resolve_cookies_file(cookies_file)

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "color": "never",
    }
    if resolved_cookies is not None:
        ydl_opts["cookiefile"] = str(resolved_cookies)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(cleaned_url, download=False)
    except (DownloadError, ExtractorError) as exc:
        raise YouTubeDownloadError(_translate_ytdlp_error(exc, "mengambil info video")) from exc
    except Exception as exc:
        raise YouTubeDownloadError(_translate_ytdlp_error(exc, "mengambil info video")) from exc

    if not isinstance(info, dict):
        raise YouTubeDownloadError("Gagal mengambil info video: respons YouTube kosong.")

    if info.get("_type") == "playlist":
        raise YouTubeDownloadError(
            "Link mengarah ke playlist, bukan 1 video tunggal. Masukkan link video YouTube spesifik."
        )

    if info.get("is_live"):
        raise YouTubeDownloadError(
            "Video sedang siaran langsung (live stream) dan belum didukung. Gunakan video yang sudah selesai."
        )

    video_id = str(info.get("id") or extract_youtube_id(cleaned_url) or "").strip()
    if not video_id:
        raise YouTubeDownloadError("Gagal membaca ID video YouTube.")

    thumbnail = str(info.get("thumbnail") or "").strip()
    if not thumbnail:
        thumbnails = info.get("thumbnails")
        if isinstance(thumbnails, list) and thumbnails:
            last_thumb = thumbnails[-1]
            if isinstance(last_thumb, dict):
                thumbnail = str(last_thumb.get("url") or "").strip()

    raw_duration = info.get("duration")
    try:
        duration = float(raw_duration) if raw_duration is not None else 0.0
    except (TypeError, ValueError):
        duration = 0.0

    return {
        "id": video_id,
        "title": str(info.get("title") or "Untitled YouTube Video").strip(),
        "duration": duration,
        "thumbnail": thumbnail,
        "channel": str(info.get("channel") or info.get("uploader") or "").strip(),
        "webpage_url": str(info.get("webpage_url") or cleaned_url).strip(),
    }


def _find_downloaded_file(directory: Path, prefix: str) -> Path | None:
    """Mencari file hasil unduhan yt-dlp berdasarkan prefix nama file."""
    candidates = [
        path
        for path in directory.glob(f"{prefix}.*")
        if path.is_file() and not path.name.endswith(".part")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _convert_to_groq_mp3(source_audio: Path, target_mp3: Path, ffmpeg_bin: str, bitrate: str) -> None:
    """Mengonversi stream audio ke .mp3 mono 16kHz bitrate rendah via FFmpeg."""
    command: list[str] = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source_audio),
        "-vn",
        "-ac",
        str(DEFAULT_AUDIO_CHANNELS),
        "-ar",
        str(DEFAULT_AUDIO_SAMPLE_RATE),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(target_mp3),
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
        target_mp3.unlink(missing_ok=True)
        raise YouTubeDownloadError(
            f"Gagal menjalankan FFmpeg untuk konversi audio YouTube: {exc}"
        ) from exc

    if result.returncode != 0:
        target_mp3.unlink(missing_ok=True)
        detail = _format_stderr_tail(result.stderr)
        raise YouTubeDownloadError(
            f"FFmpeg gagal mengonversi audio YouTube (exit code {result.returncode}).\nDetail:\n{detail}"
        )


def _ensure_mp4_output(candidate_prefix: str, target_path: Path, ffmpeg_bin: str) -> Path:
    """Memastikan file hasil unduhan segmen tersedia sebagai .mp4 di target_path."""
    expected_mp4 = TEMP_DIR / f"{candidate_prefix}.mp4"
    if expected_mp4.is_file() and expected_mp4.stat().st_size > 0:
        if expected_mp4 != target_path:
            target_path.unlink(missing_ok=True)
            expected_mp4.replace(target_path)
        return target_path

    alt_file = _find_downloaded_file(TEMP_DIR, candidate_prefix)
    if alt_file is None or alt_file.stat().st_size == 0:
        raise YouTubeDownloadError(
            f"File segmen video YouTube kosong atau tidak terbuat: {target_path}"
        )

    remux_cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(alt_file),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(target_path),
    ]
    res = subprocess.run(
        remux_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    alt_file.unlink(missing_ok=True)
    if res.returncode != 0:
        target_path.unlink(missing_ok=True)
        detail = _format_stderr_tail(res.stderr)
        raise YouTubeDownloadError(
            f"FFmpeg gagal mengonversi segmen ke .mp4 (exit code {res.returncode}).\nDetail:\n{detail}"
        )
    if not target_path.is_file() or target_path.stat().st_size == 0:
        target_path.unlink(missing_ok=True)
        raise YouTubeDownloadError(
            f"File segmen video YouTube kosong atau tidak terbuat: {target_path}"
        )
    return target_path


def download_audio_only(
    url: str,
    output_audio_path: Path | str | None = None,
    *,
    bitrate: str = DEFAULT_AUDIO_BITRATE,
    force_refresh: bool = False,
    cookies_file: Path | str | None = None,
) -> Path:
    """Mengunduh hanya stream audio terbaik lalu konversi ke .mp3 mono 16kHz (< 25MB)."""
    cleaned_url = validate_youtube_url(url)
    if bitrate not in ALLOWED_AUDIO_BITRATES:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_BITRATES))
        raise ValueError(
            f"Bitrate '{bitrate}' tidak didukung. Gunakan salah satu dari: {allowed}."
        )
    resolved_cookies = _resolve_cookies_file(cookies_file)
    ffmpeg_bin = _ensure_ffmpeg()
    ensure_workspace_dirs()

    video_id = extract_youtube_id(cleaned_url) or uuid.uuid4().hex[:11]
    target_path = (
        Path(output_audio_path)
        if output_audio_path is not None
        else TEMP_DIR / f"yt_{video_id}.mp3"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if not force_refresh and target_path.is_file():
        cached_size = target_path.stat().st_size
        if 0 < cached_size <= MAX_GROQ_AUDIO_SIZE_BYTES:
            return target_path

    tmp_prefix = f"_tmp_yt_audio_{uuid.uuid4().hex[:8]}"
    ydl_opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "overwrites": True,
        "quiet": True,
        "no_warnings": True,
        "color": "never",
        "ffmpeg_location": str(Path(ffmpeg_bin).parent),
        "outtmpl": str(TEMP_DIR / f"{tmp_prefix}.%(ext)s"),
    }
    if resolved_cookies is not None:
        ydl_opts["cookiefile"] = str(resolved_cookies)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([cleaned_url])

        raw_audio_path = _find_downloaded_file(TEMP_DIR, tmp_prefix)
        if raw_audio_path is None or raw_audio_path.stat().st_size == 0:
            raise YouTubeDownloadError(
                "Stream audio YouTube gagal terunduh atau file sementara kosong."
            )

        _convert_to_groq_mp3(raw_audio_path, target_path, ffmpeg_bin, bitrate)
    except (DownloadError, ExtractorError) as exc:
        target_path.unlink(missing_ok=True)
        raise YouTubeDownloadError(
            _translate_ytdlp_error(exc, "mengunduh audio YouTube")
        ) from exc
    except YouTubeDownloadError:
        target_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        raise YouTubeDownloadError(
            _translate_ytdlp_error(exc, "mengunduh audio YouTube")
        ) from exc
    finally:
        for leftover in TEMP_DIR.glob(f"{tmp_prefix}.*"):
            leftover.unlink(missing_ok=True)

    if not target_path.is_file() or target_path.stat().st_size == 0:
        target_path.unlink(missing_ok=True)
        raise YouTubeDownloadError(f"File audio hasil konversi kosong: {target_path}")

    size_bytes = target_path.stat().st_size
    if size_bytes > MAX_GROQ_AUDIO_SIZE_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        raise YouTubeDownloadError(
            f"Ukuran audio ({size_mb:.2f} MB) melebihi batas {MAX_GROQ_AUDIO_SIZE_MB} MB Groq API. "
            "Coba gunakan bitrate '32k' atau pilih video berdurasi lebih pendek."
        )

    return target_path


def download_video_segment(
    url: str,
    start_time: float,
    end_time: float,
    output_name: str,
    *,
    max_height: int = DEFAULT_MAX_VIDEO_HEIGHT,
    cookies_file: Path | str | None = None,
) -> Path:
    """Mengunduh 1 potongan segmen video YouTube (hingga 1080p .mp4) ke workspace/temp/."""
    cleaned_url = validate_youtube_url(url)

    start_val = float(start_time)
    end_val = float(end_time)
    if start_val < 0:
        raise ValueError(f"start_time tidak boleh negatif (diterima: {start_time}).")
    if end_val <= start_val:
        raise ValueError(
            f"end_time ({end_time}) harus lebih besar dari start_time ({start_time})."
        )
    if not isinstance(output_name, str) or not output_name.strip():
        raise ValueError("output_name tidak boleh kosong.")
    if isinstance(max_height, bool) or not isinstance(max_height, int) or max_height < 144:
        raise ValueError(f"max_height harus berupa bilangan bulat >= 144 (diterima: {max_height}).")

    resolved_cookies = _resolve_cookies_file(cookies_file)
    ffmpeg_bin = _ensure_ffmpeg()
    ensure_workspace_dirs()

    clean_stem = _sanitize_stem(output_name)
    target_path = TEMP_DIR / f"{clean_stem}.mp4"
    target_path.unlink(missing_ok=True)

    base_opts: dict[str, Any] = {
        "download_ranges": download_range_func(None, [(start_val, end_val)]),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "overwrites": True,
        "quiet": True,
        "no_warnings": True,
        "color": "never",
        "retries": 2,
        "fragment_retries": 2,
        "concurrent_fragment_downloads": 1,
        "external_downloader_args": {
            "ffmpeg_i": [
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "5",
            ]
        },
        "ffmpeg_location": str(Path(ffmpeg_bin).parent),
        "outtmpl": str(TEMP_DIR / f"{clean_stem}.%(ext)s"),
    }
    if resolved_cookies is not None:
        base_opts["cookiefile"] = str(resolved_cookies)

    strategies = _build_segment_strategies(max_height)
    attempt_errors: list[tuple[str, Exception]] = []

    for attempt_idx, (strategy_name, delay_sec, strategy_opts) in enumerate(strategies, start=1):
        for leftover in TEMP_DIR.glob(f"{clean_stem}.*"):
            leftover.unlink(missing_ok=True)

        ydl_opts = {**base_opts, **strategy_opts}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([cleaned_url])
            return _ensure_mp4_output(clean_stem, target_path, ffmpeg_bin)
        except (DownloadError, ExtractorError) as exc:
            target_path.unlink(missing_ok=True)
            attempt_errors.append((strategy_name, exc))
            if _is_non_retryable_ytdlp_error(exc):
                raise YouTubeDownloadError(
                    _translate_ytdlp_error(exc, "mengunduh segmen video YouTube")
                ) from exc
            if attempt_idx < len(strategies):
                logger.warning(
                    "Unduhan segmen YouTube gagal pada strategi '%s' (%s). Mencoba strategi berikutnya...",
                    strategy_name,
                    _strip_ansi(str(exc)),
                )
                if delay_sec > 0:
                    time.sleep(delay_sec)
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            attempt_errors.append((strategy_name, exc))
            if _is_non_retryable_ytdlp_error(exc):
                raise YouTubeDownloadError(
                    _translate_ytdlp_error(exc, "mengunduh segmen video YouTube")
                ) from exc
            if attempt_idx < len(strategies):
                logger.warning(
                    "Unduhan segmen YouTube gagal pada strategi '%s' (%s). Mencoba strategi berikutnya...",
                    strategy_name,
                    _strip_ansi(str(exc)),
                )
                if delay_sec > 0:
                    time.sleep(delay_sec)

    for leftover in TEMP_DIR.glob(f"{clean_stem}.*"):
        leftover.unlink(missing_ok=True)

    primary_exc = _pick_primary_error(attempt_errors)
    raise YouTubeDownloadError(
        _translate_ytdlp_error(primary_exc, "mengunduh segmen video YouTube")
    ) from primary_exc


def _make_batch_ranges(specs: list[tuple[float, float, str]]):
    """Membuat callback download_ranges multi-segmen untuk 1 sesi YoutubeDL."""

    def _ranges(info_dict: Any, ydl: Any):
        for idx, (s, e, stem) in enumerate(specs, start=1):
            yield {"start_time": s, "end_time": e, "index": idx, "title": stem}

    return _ranges


def download_video_segments(
    url: str,
    segments: list[tuple[float, float, str]],
    *,
    max_height: int = DEFAULT_MAX_VIDEO_HEIGHT,
    cookies_file: Path | str | None = None,
) -> list[Path]:
    """Mengunduh beberapa segmen klip sekaligus dalam 1 sesi yt-dlp (hemat request & anti-bot)."""
    cleaned_url = validate_youtube_url(url)
    if not segments:
        raise ValueError("Daftar segmen tidak boleh kosong.")
    if isinstance(max_height, bool) or not isinstance(max_height, int) or max_height < 144:
        raise ValueError(f"max_height harus berupa bilangan bulat >= 144 (diterima: {max_height}).")

    normalized_specs: list[tuple[float, float, str]] = []
    for start_time, end_time, output_name in segments:
        s_val = float(start_time)
        e_val = float(end_time)
        if s_val < 0:
            raise ValueError(f"start_time tidak boleh negatif (diterima: {start_time}).")
        if e_val <= s_val:
            raise ValueError(
                f"end_time ({end_time}) harus lebih besar dari start_time ({start_time})."
            )
        if not isinstance(output_name, str) or not output_name.strip():
            raise ValueError("output_name tidak boleh kosong.")
        normalized_specs.append((s_val, e_val, _sanitize_stem(output_name)))

    if len(normalized_specs) == 1:
        s_val, e_val, stem = normalized_specs[0]
        return [
            download_video_segment(
                cleaned_url,
                s_val,
                e_val,
                stem,
                max_height=max_height,
                cookies_file=cookies_file,
            )
        ]

    resolved_cookies = _resolve_cookies_file(cookies_file)
    ffmpeg_bin = _ensure_ffmpeg()
    ensure_workspace_dirs()

    batch_prefix = f"_yt_batch_{uuid.uuid4().hex[:8]}"
    base_opts: dict[str, Any] = {
        "download_ranges": _make_batch_ranges(normalized_specs),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "overwrites": True,
        "quiet": True,
        "no_warnings": True,
        "color": "never",
        "retries": 2,
        "fragment_retries": 2,
        "concurrent_fragment_downloads": 1,
        "external_downloader_args": {
            "ffmpeg_i": [
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "5",
            ]
        },
        "ffmpeg_location": str(Path(ffmpeg_bin).parent),
        "outtmpl": str(TEMP_DIR / f"{batch_prefix}_%(section_number)02d.%(ext)s"),
    }
    if resolved_cookies is not None:
        base_opts["cookiefile"] = str(resolved_cookies)

    strategies = _build_segment_strategies(max_height)
    attempt_errors: list[tuple[str, Exception]] = []

    try:
        for attempt_idx, (strategy_name, delay_sec, strategy_opts) in enumerate(strategies, start=1):
            for leftover in TEMP_DIR.glob(f"{batch_prefix}_*"):
                leftover.unlink(missing_ok=True)

            ydl_opts = {**base_opts, **strategy_opts}
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([cleaned_url])

                results: list[Path] = []
                for idx, (_, _, stem) in enumerate(normalized_specs, start=1):
                    target_path = TEMP_DIR / f"{stem}.mp4"
                    results.append(
                        _ensure_mp4_output(
                            f"{batch_prefix}_{idx:02d}",
                            target_path,
                            ffmpeg_bin,
                        )
                    )
                return results
            except (DownloadError, ExtractorError) as exc:
                attempt_errors.append((strategy_name, exc))
                if _is_non_retryable_ytdlp_error(exc):
                    raise YouTubeDownloadError(
                        _translate_ytdlp_error(exc, "mengunduh segmen video YouTube")
                    ) from exc
                if attempt_idx < len(strategies):
                    logger.warning(
                        "Batch unduhan segmen YouTube gagal pada strategi '%s' (%s). Mencoba strategi berikutnya...",
                        strategy_name,
                        _strip_ansi(str(exc)),
                    )
                    if delay_sec > 0:
                        time.sleep(delay_sec)
            except Exception as exc:
                attempt_errors.append((strategy_name, exc))
                if _is_non_retryable_ytdlp_error(exc):
                    raise YouTubeDownloadError(
                        _translate_ytdlp_error(exc, "mengunduh segmen video YouTube")
                    ) from exc
                if attempt_idx < len(strategies):
                    logger.warning(
                        "Batch unduhan segmen YouTube gagal pada strategi '%s' (%s). Mencoba strategi berikutnya...",
                        strategy_name,
                        _strip_ansi(str(exc)),
                    )
                    if delay_sec > 0:
                        time.sleep(delay_sec)
    finally:
        for leftover in TEMP_DIR.glob(f"{batch_prefix}_*"):
            leftover.unlink(missing_ok=True)

    primary_exc = _pick_primary_error(attempt_errors)
    raise YouTubeDownloadError(
        _translate_ytdlp_error(primary_exc, "mengunduh segmen video YouTube")
    ) from primary_exc
