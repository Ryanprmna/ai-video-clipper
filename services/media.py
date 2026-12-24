"""Wrapper FFmpeg untuk ekstraksi audio dan render klip vertikal 9:16 (Windows-safe)."""

import re
import shutil
import subprocess
import uuid
from pathlib import Path

from config import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_AUDIO_CHANNELS,
    DEFAULT_AUDIO_SAMPLE_RATE,
    MAX_GROQ_AUDIO_SIZE_BYTES,
    MAX_GROQ_AUDIO_SIZE_MB,
    OUTPUT_DIR,
    TEMP_DIR,
    ensure_workspace_dirs,
)

ALLOWED_AUDIO_BITRATES: frozenset[str] = frozenset({"32k", "48k"})
ALLOWED_CROP_MODES: frozenset[str] = frozenset({"center", "face_track"})
ALLOWED_VIDEO_PRESETS: frozenset[str] = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium"}
)
DEFAULT_VIDEO_PRESET: str = "veryfast"
DEFAULT_VIDEO_CRF: int = 23
DEFAULT_VIDEO_AUDIO_BITRATE: str = "128k"
TARGET_VIDEO_WIDTH: int = 1080
TARGET_VIDEO_HEIGHT: int = 1920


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


def escape_ffmpeg_filter_path(file_path: Path | str) -> str:
    """Meng-escape path file Windows agar aman di dalam filter FFmpeg (misal `ass='...'`)."""
    resolved = Path(file_path).resolve().as_posix()
    return resolved.replace(":", "\\:").replace("'", "\\'")


def _resolve_unique_path(target_path: Path) -> Path:
    """Menambahkan akhiran `_2`, `_3`, dst. jika file tujuan sudah ada."""
    if not target_path.exists():
        return target_path

    counter = 2
    while True:
        candidate = target_path.with_name(
            f"{target_path.stem}_{counter}{target_path.suffix}"
        )
        if not candidate.exists():
            return candidate
        counter += 1


def build_safe_output_path(
    output_dir: Path | str = OUTPUT_DIR,
    title: str = "clip",
    *,
    prefix: str = "",
    ext: str = ".mp4",
    max_slug_length: int = 50,
    overwrite: bool = False,
) -> Path:
    """Membuat path output aman untuk Windows dari judul klip tanpa menimpa file lama.

    Args:
        output_dir: Direktori output tujuan (default: `OUTPUT_DIR`).
        title: Judul klip untuk dijadikan slug nama file.
        prefix: Awalan opsional (misal `"clip_01"`).
        ext: Ekstensi file output (default: `".mp4"`).
        max_slug_length: Batas maksimal panjang slug judul (default: 50).
        overwrite: Jika False dan file sudah ada, otomatis tambah akhiran `_2`, `_3`, dst.

    Returns:
        Path file tujuan yang aman digunakan di Windows.
    """
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(title)).strip("_").lower()
    if max_slug_length > 0:
        slug = slug[:max_slug_length].strip("_")
    if not slug:
        slug = "clip"

    clean_prefix = re.sub(r"[^a-zA-Z0-9]+", "_", str(prefix)).strip("_").lower()
    stem = f"{clean_prefix}_{slug}" if clean_prefix else slug

    clean_ext = str(ext).strip() or ".mp4"
    if not clean_ext.startswith("."):
        clean_ext = f".{clean_ext}"

    candidate = Path(output_dir) / f"{stem}{clean_ext}"
    if overwrite:
        return candidate
    return _resolve_unique_path(candidate)


def _run_ffmpeg_command(
    command: list[str],
    context_label: str,
    target_path: Path,
) -> None:
    """Menjalankan perintah FFmpeg dan melempar MediaProcessingError bila gagal."""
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
        target_path.unlink(missing_ok=True)
        raise MediaProcessingError(
            f"Gagal menjalankan FFmpeg untuk {context_label}: {exc}"
        ) from exc

    if result.returncode != 0:
        target_path.unlink(missing_ok=True)
        stderr_tail = _format_stderr_tail(result.stderr)
        raise MediaProcessingError(
            f"FFmpeg gagal saat {context_label} "
            f"(exit code {result.returncode}).\nDetail:\n{stderr_tail}"
        )


def _render_clip_face_track(
    ffmpeg_bin: str,
    source_path: Path,
    target_path: Path,
    start_val: float,
    duration: float,
    subtitle_path: Path | None,
    preset: str,
    crf: int,
) -> Path:
    """Memotong klip ke CFR, crop 9:16 via tracker, lalu mux audio asli + subtitle .ass."""
    from services.tracker import TrackingError, track_and_crop_video

    run_id = uuid.uuid4().hex[:8]
    temp_cut = TEMP_DIR / f"_tmp_cut_{run_id}.mp4"
    temp_tracked = TEMP_DIR / f"_tmp_tracked_{run_id}.mp4"

    try:
        cut_command: list[str] = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_val:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-fps_mode",
            "cfr",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            DEFAULT_VIDEO_AUDIO_BITRATE,
            str(temp_cut),
        ]
        _run_ffmpeg_command(cut_command, f"memotong klip '{source_path.name}'", temp_cut)

        try:
            track_and_crop_video(
                temp_cut,
                temp_tracked,
                output_width=TARGET_VIDEO_WIDTH,
                output_height=TARGET_VIDEO_HEIGHT,
            )
        except TrackingError as exc:
            raise MediaProcessingError(str(exc)) from exc

        mux_command: list[str] = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(temp_tracked),
            "-i",
            str(temp_cut),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
        ]
        if subtitle_path is not None:
            escaped_ass = escape_ffmpeg_filter_path(subtitle_path)
            mux_command.extend(["-vf", f"ass='{escaped_ass}'"])
        mux_command.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                str(target_path),
            ]
        )
        _run_ffmpeg_command(
            mux_command,
            f"menggabungkan audio & subtitle klip '{source_path.name}'",
            target_path,
        )
    finally:
        temp_cut.unlink(missing_ok=True)
        temp_tracked.unlink(missing_ok=True)

    if not target_path.exists() or target_path.stat().st_size == 0:
        target_path.unlink(missing_ok=True)
        raise MediaProcessingError(
            f"File video hasil render kosong atau tidak terbuat: {target_path}"
        )

    return target_path


def render_clip(
    video_path: Path | str,
    output_path: Path | str,
    start_time: float,
    end_time: float,
    ass_path: Path | str | None = None,
    *,
    crop_mode: str = "center",
    preset: str = DEFAULT_VIDEO_PRESET,
    crf: int = DEFAULT_VIDEO_CRF,
    overwrite: bool = False,
) -> Path:
    """Memotong video, crop ke 9:16 (1080x1920), dan burn-in subtitle `.ass`.

    Args:
        video_path: Path ke file video sumber.
        output_path: Path file `.mp4` hasil render.
        start_time: Waktu mulai klip dalam detik (>= 0).
        end_time: Waktu selesai klip dalam detik (> start_time).
        ass_path: Path file subtitle `.ass` opsional untuk di-burn-in.
        crop_mode: Mode crop 9:16 (`"center"` atau `"face_track"`).
        preset: Preset encoding x264 ringan (`veryfast` default untuk CPU i5-1035G1).
        crf: Kualitas encoding x264 (0-51, default 23).
        overwrite: Jika False (default) dan `output_path` sudah ada, otomatis
            simpan ke nama unik dengan akhiran `_2`, `_3`, dst.

    Returns:
        Path ke file video `.mp4` hasil render (mungkin berbeda jika anti-timpa aktif).

    Raises:
        FileNotFoundError: Jika video sumber, file `.ass`, atau FFmpeg tidak ditemukan.
        ValueError: Jika rentang waktu, `crop_mode`, preset, crf, atau tipe path tidak valid.
        MediaProcessingError: Jika FFmpeg atau face tracker gagal merender / output kosong.
    """
    source_path = Path(video_path)
    if not source_path.exists():
        raise FileNotFoundError(f"File video tidak ditemukan: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path video sumber bukan sebuah file: {source_path}")

    start_val = float(start_time)
    end_val = float(end_time)
    if start_val < 0:
        raise ValueError(f"start_time tidak boleh negatif (diterima: {start_time}).")
    if end_val <= start_val:
        raise ValueError(
            f"end_time ({end_time}) harus lebih besar dari start_time ({start_time})."
        )
    duration = end_val - start_val

    if crop_mode not in ALLOWED_CROP_MODES:
        allowed = ", ".join(sorted(ALLOWED_CROP_MODES))
        raise ValueError(
            f"Mode crop '{crop_mode}' tidak didukung. Gunakan salah satu dari: {allowed}."
        )

    subtitle_path: Path | None = None
    if ass_path is not None:
        subtitle_path = Path(ass_path)
        if not subtitle_path.exists():
            raise FileNotFoundError(f"File subtitle .ass tidak ditemukan: {subtitle_path}")
        if not subtitle_path.is_file():
            raise ValueError(f"Path subtitle .ass bukan sebuah file: {subtitle_path}")

    if preset not in ALLOWED_VIDEO_PRESETS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_PRESETS))
        raise ValueError(
            f"Preset encoding '{preset}' tidak didukung. Gunakan salah satu dari: {allowed}."
        )

    if isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= 51):
        raise ValueError(f"Nilai crf harus bilangan bulat 0-51 (diterima: {crf}).")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "FFmpeg tidak ditemukan di PATH sistem. "
            "Pastikan FFmpeg sudah terinstal dan ditambahkan ke Environment Variables Windows."
        )

    ensure_workspace_dirs()
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        target_path = _resolve_unique_path(target_path)

    if crop_mode == "face_track":
        return _render_clip_face_track(
            ffmpeg_bin=ffmpeg_bin,
            source_path=source_path,
            target_path=target_path,
            start_val=start_val,
            duration=duration,
            subtitle_path=subtitle_path,
            preset=preset,
            crf=crf,
        )

    filter_parts: list[str] = [
        "crop='min(iw,ih*9/16)':'min(ih,iw*16/9)'",
        f"scale={TARGET_VIDEO_WIDTH}:{TARGET_VIDEO_HEIGHT}:flags=lanczos",
        "setsar=1",
    ]
    if subtitle_path is not None:
        escaped_ass = escape_ffmpeg_filter_path(subtitle_path)
        filter_parts.append(f"ass='{escaped_ass}'")
    vf_chain = ",".join(filter_parts)

    command: list[str] = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start_val:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{duration:.3f}",
        "-vf",
        vf_chain,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        DEFAULT_VIDEO_AUDIO_BITRATE,
        "-movflags",
        "+faststart",
        str(target_path),
    ]

    _run_ffmpeg_command(command, f"merender klip dari '{source_path.name}'", target_path)

    if not target_path.exists() or target_path.stat().st_size == 0:
        target_path.unlink(missing_ok=True)
        raise MediaProcessingError(
            f"File video hasil render kosong atau tidak terbuat: {target_path}"
        )

    return target_path
