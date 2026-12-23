"""Integrasi Gemini API (multi-model) dengan fallback Groq LLM dan cache JSON."""

import json
import logging
import os
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    GroqError,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

from config import GEMINI_API_KEY, GROQ_API_KEY, ensure_workspace_dirs

logger = logging.getLogger(__name__)

GEMINI_MODEL: str = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
)
GROQ_FALLBACK_MODEL: str = "llama-3.3-70b-versatile"

PLACEHOLDER_GEMINI_API_KEY: str = "isi-dengan-api-key-gemini-kamu"
PLACEHOLDER_GROQ_API_KEY: str = "isi-dengan-api-key-groq-kamu"

MIN_NUM_CLIPS: int = 5
MAX_NUM_CLIPS: int = 10
TARGET_MIN_DURATION_SEC: int = 30
TARGET_MAX_DURATION_SEC: int = 90

SYSTEM_INSTRUCTION: str = (
    "Anda adalah editor video short-form profesional (TikTok, Instagram Reels, YouTube Shorts). "
    "Tugas Anda adalah menganalisis transkrip video ber-timestamp dan memilih momen terbaik "
    "yang paling menarik, bernilai, edukatif, emosional, atau memiliki hook kuat. "
    "Selalu gunakan timestamp yang akurat sesuai transkrip, potong pada batas kalimat yang utuh, "
    "dan tulis judul/hook serta alasan pemilihan dalam Bahasa Indonesia yang ringkas dan jelas."
)

GROQ_JSON_SYSTEM_INSTRUCTION: str = (
    f"{SYSTEM_INSTRUCTION}\n\n"
    "WAJIB kembalikan respons hanya berupa objek JSON valid dengan struktur persis berikut:\n"
    '{"clips": [{"title": "...", "start_time": 0.0, "end_time": 60.0, "reason": "..."}]}'
)


class AnalysisError(RuntimeError):
    """Raised when transcript loading, cache handling, or AI clip analysis fails."""


class ClipCandidate(BaseModel):
    """Satu kandidat klip hasil analisis AI."""

    title: str = Field(description="Hook atau judul singkat yang menarik perhatian.")
    start_time: float = Field(description="Waktu mulai klip dalam detik.")
    end_time: float = Field(
        description="Waktu selesai klip dalam detik, target durasi 30-90 detik."
    )
    reason: str = Field(
        description="Alasan singkat dalam Bahasa Indonesia mengapa momen ini berpotensi viral atau menarik."
    )


class ClipAnalysisResult(BaseModel):
    """Wrapper schema untuk Structured Outputs Gemini & validasi JSON Groq."""

    clips: list[ClipCandidate] = Field(
        description="Daftar kandidat klip terbaik yang dipilih dari transkrip."
    )


def _resolve_api_key() -> str:
    """Mengambil dan memvalidasi GEMINI_API_KEY dari environment."""
    api_key = (os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY).strip()
    if not api_key or api_key.lower() == PLACEHOLDER_GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY belum dikonfigurasi dengan benar. "
            "Isi GEMINI_API_KEY yang valid di file .env pada root project."
        )
    return api_key


def _resolve_groq_api_key() -> str | None:
    """Mengambil GROQ_API_KEY jika valid; mengembalikan None bila kosong/placeholder."""
    api_key = (os.getenv("GROQ_API_KEY") or GROQ_API_KEY).strip()
    if not api_key or api_key.lower() == PLACEHOLDER_GROQ_API_KEY:
        return None
    return api_key


def _resolve_model(model: str | None = None) -> str:
    """Menentukan model Gemini utama: argumen -> env GEMINI_MODEL -> konstanta default."""
    if model and model.strip():
        return model.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or GEMINI_MODEL


def _resolve_gemini_models(model: str | None = None) -> list[str]:
    """Menyusun daftar model Gemini unik berurutan untuk dicoba."""
    primary = _resolve_model(model)
    return [primary, *(name for name in GEMINI_FALLBACK_MODELS if name != primary)]


def _is_free_tier_zero_quota(message: str) -> bool:
    """Mendeteksi error 429 akibat model tidak memiliki kuota Free Tier (limit: 0)."""
    return "limit: 0" in message.lower()


def load_transcript(transcript_source: dict[str, Any] | Path | str) -> dict[str, Any]:
    """Memuat data transkrip dari dictionary atau file JSON.

    Args:
        transcript_source: Dict hasil `transcribe_audio()` atau path ke file `.json`.

    Returns:
        Dictionary data transkrip.

    Raises:
        FileNotFoundError: Jika file JSON tidak ditemukan.
        ValueError: Jika path bukan sebuah file.
        TypeError: Jika tipe `transcript_source` tidak didukung.
        AnalysisError: Jika file JSON gagal dibaca, rusak, atau bukan objek JSON.
    """
    if isinstance(transcript_source, dict):
        return transcript_source

    if not isinstance(transcript_source, (Path, str)):
        raise TypeError(
            "transcript_data harus berupa dict, Path, atau str menuju file JSON transkrip."
        )

    source_path = Path(transcript_source)
    if not source_path.exists():
        raise FileNotFoundError(f"File transkrip JSON tidak ditemukan: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path transkrip bukan sebuah file: {source_path}")

    try:
        raw_content = source_path.read_text(encoding="utf-8")
        data = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise AnalysisError(
            f"File transkrip bukan JSON yang valid: {source_path}"
        ) from exc
    except OSError as exc:
        raise AnalysisError(
            f"Gagal membaca file transkrip '{source_path}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise AnalysisError(
            f"Format file transkrip tidak valid (harus berupa objek JSON): {source_path}"
        )

    return data


def _load_cached_clips(cache_path: Path) -> list[dict[str, Any]]:
    """Membaca dan memvalidasi kandidat klip dari file cache JSON."""
    try:
        raw_content = cache_path.read_text(encoding="utf-8")
        data = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise AnalysisError(
            f"File cache analisis klip rusak atau bukan JSON valid: {cache_path}. "
            "Hapus file tersebut atau jalankan ulang dengan force_refresh=True."
        ) from exc
    except OSError as exc:
        raise AnalysisError(
            f"Gagal membaca file cache analisis klip '{cache_path}': {exc}"
        ) from exc

    if not isinstance(data, list) or not data:
        raise AnalysisError(
            f"Format file cache analisis klip tidak valid (harus berupa array JSON non-kosong): {cache_path}. "
            "Hapus file tersebut atau jalankan ulang dengan force_refresh=True."
        )

    validated_clips: list[dict[str, Any]] = []
    for item in data:
        try:
            candidate = ClipCandidate.model_validate(item)
        except ValidationError as exc:
            raise AnalysisError(
                f"Isi file cache analisis klip tidak sesuai schema: {cache_path}. "
                "Hapus file tersebut atau jalankan ulang dengan force_refresh=True."
            ) from exc
        validated_clips.append(
            {
                "title": candidate.title.strip(),
                "start_time": float(candidate.start_time),
                "end_time": float(candidate.end_time),
                "reason": candidate.reason.strip(),
            }
        )

    return validated_clips


def _save_cached_clips(cache_path: Path, clips: list[dict[str, Any]]) -> None:
    """Menyimpan kandidat klip hasil analisis ke file cache JSON (UTF-8)."""
    try:
        ensure_workspace_dirs()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(clips, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise AnalysisError(
            f"Gagal menyimpan cache analisis klip ke '{cache_path}': {exc}"
        ) from exc


def _safe_float(value: Any) -> float | None:
    """Mengonversi nilai ke float secara aman, atau None jika tidak valid."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_transcript_segments(
    transcript_data: dict[str, Any],
) -> tuple[str, float | None]:
    """Menggabungkan segmen transkrip menjadi baris `[start - end] text`."""
    lines: list[str] = []
    max_end_seen: float | None = None

    raw_duration = _safe_float(transcript_data.get("duration"))
    if raw_duration is not None and raw_duration > 0:
        max_end_seen = raw_duration

    segments = transcript_data.get("segments")
    if isinstance(segments, list):
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text", "")).strip()
            start = _safe_float(seg.get("start"))
            end = _safe_float(seg.get("end"))
            if not text or start is None or end is None:
                continue
            if end < start:
                continue
            lines.append(f"[{start:.2f} - {end:.2f}] {text}")
            if max_end_seen is None or end > max_end_seen:
                max_end_seen = end

    if not lines:
        words = transcript_data.get("words")
        if isinstance(words, list):
            chunk_size = 10
            valid_words: list[tuple[float, float, str]] = []
            for item in words:
                if not isinstance(item, dict):
                    continue
                word_text = str(item.get("word", "")).strip()
                start = _safe_float(item.get("start"))
                end = _safe_float(item.get("end"))
                if not word_text or start is None or end is None or end < start:
                    continue
                valid_words.append((start, end, word_text))

            for idx in range(0, len(valid_words), chunk_size):
                chunk = valid_words[idx : idx + chunk_size]
                chunk_start = chunk[0][0]
                chunk_end = chunk[-1][1]
                chunk_text = " ".join(w[2] for w in chunk)
                lines.append(f"[{chunk_start:.2f} - {chunk_end:.2f}] {chunk_text}")
                if max_end_seen is None or chunk_end > max_end_seen:
                    max_end_seen = chunk_end

    if not lines:
        raise ValueError(
            "Data transkrip tidak memiliki segmen atau teks yang dapat dianalisis."
        )

    return "\n".join(lines), max_end_seen


def _build_analysis_prompt(
    formatted_transcript: str,
    num_clips: int,
    max_duration: float | None,
) -> str:
    """Menyusun prompt analisis klip dengan panduan timestamp dan durasi."""
    duration_info = (
        f"Total durasi video sekitar {max_duration:.2f} detik (rentang valid: 0.00 sampai {max_duration:.2f})."
        if max_duration is not None
        else "Gunakan hanya timestamp yang muncul di dalam transkrip."
    )

    return (
        f"Analisis transkrip video berikut dan pilih tepat {num_clips} kandidat klip pendek terbaik.\n\n"
        f"Aturan pemilihan:\n"
        f"- {duration_info}\n"
        f"- Target durasi setiap klip: {TARGET_MIN_DURATION_SEC}-{TARGET_MAX_DURATION_SEC} detik "
        f"(jika total durasi video di bawah {TARGET_MIN_DURATION_SEC} detik, sesuaikan dengan batas video).\n"
        f"- Pastikan `start_time` dan `end_time` mengikuti batas awal/akhir kalimat yang utuh pada transkrip.\n"
        f"- Hindari tumpang tindih berlebihan antar kandidat klip dan urutkan dari yang paling menarik.\n"
        f"- Untuk setiap klip, berikan `title` yang memikat dan `reason` singkat dalam Bahasa Indonesia.\n\n"
        f"Transkrip:\n{formatted_transcript}"
    )


def _extract_structured_result(response: Any) -> ClipAnalysisResult:
    """Mengekstrak dan memvalidasi ClipAnalysisResult dari respons Gemini."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, ClipAnalysisResult):
        return parsed
    if isinstance(parsed, dict):
        try:
            return ClipAnalysisResult.model_validate(parsed)
        except ValidationError as exc:
            raise AnalysisError(
                f"Format hasil terstruktur Gemini tidak sesuai schema: {exc}"
            ) from exc

    raw_text = getattr(response, "text", None)
    if isinstance(raw_text, str) and raw_text.strip():
        try:
            return ClipAnalysisResult.model_validate_json(raw_text)
        except ValidationError as exc:
            raise AnalysisError(
                f"Respons JSON dari Gemini tidak sesuai schema kandidat klip: {exc}"
            ) from exc

    raise AnalysisError(
        "Gemini API tidak mengembalikan respons terstruktur yang valid. "
        "Coba ulangi analisis beberapa saat lagi."
    )


def _call_gemini_model(
    client: genai.Client,
    model_name: str,
    prompt: str,
) -> ClipAnalysisResult:
    """Memanggil satu model Gemini dengan Structured Outputs."""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=ClipAnalysisResult,
        ),
    )
    return _extract_structured_result(response)


def _analyze_with_groq(
    prompt: str,
    groq_api_key: str,
    model_name: str = GROQ_FALLBACK_MODEL,
) -> ClipAnalysisResult:
    """Fallback analisis kandidat klip menggunakan Groq LLM dalam mode JSON."""
    client = Groq(api_key=groq_api_key)
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": GROQ_JSON_SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
    except AuthenticationError as exc:
        raise AnalysisError(
            "Autentikasi Groq API gagal saat fallback. Periksa kembali GROQ_API_KEY di file .env."
        ) from exc
    except RateLimitError as exc:
        raise AnalysisError(
            "Kuota atau rate limit Groq API tercapai saat fallback. Tunggu beberapa saat lalu coba lagi."
        ) from exc
    except APITimeoutError as exc:
        raise AnalysisError(
            "Permintaan fallback ke Groq API timeout. Periksa koneksi internet Anda."
        ) from exc
    except APIConnectionError as exc:
        raise AnalysisError(
            "Gagal terhubung ke Groq API saat fallback. Periksa koneksi internet Anda."
        ) from exc
    except APIStatusError as exc:
        raise AnalysisError(
            f"Groq API mengembalikan error saat fallback (HTTP {exc.status_code}): {exc.message}"
        ) from exc
    except GroqError as exc:
        raise AnalysisError(
            f"Terjadi kesalahan Groq SDK saat fallback: {exc}"
        ) from exc

    choices = getattr(completion, "choices", None) or []
    content = getattr(getattr(choices[0], "message", None), "content", None) if choices else None
    if not isinstance(content, str) or not content.strip():
        raise AnalysisError(
            "Groq API tidak mengembalikan konten JSON yang valid saat fallback."
        )

    try:
        return ClipAnalysisResult.model_validate_json(content)
    except ValidationError as exc:
        raise AnalysisError(
            f"Respons JSON dari Groq API tidak sesuai schema kandidat klip: {exc}"
        ) from exc


def _sanitize_clips(
    clips: list[ClipCandidate],
    num_clips: int,
    max_duration: float | None,
) -> list[dict[str, Any]]:
    """Membersihkan, melakukan clamping timestamp, dan membatasi jumlah klip."""
    sanitized: list[dict[str, Any]] = []
    rounded_max = round(max_duration, 2) if max_duration is not None else None

    for clip in clips:
        title = clip.title.strip()
        reason = clip.reason.strip()
        start_time = max(0.0, round(float(clip.start_time), 2))
        end_time = round(float(clip.end_time), 2)

        if rounded_max is not None and end_time > rounded_max:
            end_time = rounded_max

        if not title or not reason or end_time <= start_time:
            continue

        sanitized.append(
            {
                "title": title,
                "start_time": start_time,
                "end_time": end_time,
                "reason": reason,
            }
        )

        if len(sanitized) >= num_clips:
            break

    if not sanitized:
        raise AnalysisError(
            "Tidak ada kandidat klip valid yang dihasilkan oleh AI."
        )

    return sanitized


def analyze_transcript(
    transcript_data: dict[str, Any] | Path | str,
    num_clips: int = 5,
    cache_json_path: Path | str | None = None,
    *,
    model: str | None = None,
    fallback_to_groq: bool = True,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Menganalisis transkrip dengan Gemini (multi-model) dan fallback Groq LLM.

    Args:
        transcript_data: Dict hasil `transcribe_audio()` atau path ke file `.json`.
        num_clips: Jumlah kandidat klip yang diinginkan (5 sampai 10).
        cache_json_path: Path file cache JSON opsional untuk menyimpan/membaca hasil.
        model: Nama model Gemini utama opsional. Jika None, memakai env `GEMINI_MODEL`
            atau default `gemini-3.5-flash`.
        fallback_to_groq: Jika True, otomatis fallback ke Groq (`llama-3.3-70b-versatile`)
            bila seluruh model Gemini gagal karena error sementara, kuota, atau ketersediaan.
        force_refresh: Jika True, abaikan cache yang sudah ada dan panggil API ulang.

    Returns:
        List of dict berisi key `title`, `start_time`, `end_time`, dan `reason`.

    Raises:
        ValueError: Jika `num_clips` di luar 5-10, path cache bukan file, transkrip kosong,
            atau `GEMINI_API_KEY` belum dikonfigurasi.
        FileNotFoundError: Jika path JSON transkrip tidak ditemukan.
        TypeError: Jika tipe `transcript_data` tidak didukung.
        AnalysisError: Jika pembacaan JSON/cache gagal, semua provider gagal, atau hasil tidak valid.
    """
    if isinstance(num_clips, bool) or not isinstance(num_clips, int):
        raise ValueError("num_clips harus berupa bilangan bulat antara 5 sampai 10.")
    if not (MIN_NUM_CLIPS <= num_clips <= MAX_NUM_CLIPS):
        raise ValueError(
            f"num_clips harus berada dalam rentang {MIN_NUM_CLIPS}-{MAX_NUM_CLIPS} "
            f"(diterima: {num_clips})."
        )

    target_cache: Path | None = (
        Path(cache_json_path) if cache_json_path is not None else None
    )
    if target_cache is not None and not force_refresh and target_cache.exists():
        if not target_cache.is_file():
            raise ValueError(
                f"Path cache analisis klip bukan sebuah file: {target_cache}"
            )
        return _load_cached_clips(target_cache)

    data = load_transcript(transcript_data)
    formatted_transcript, max_duration = _format_transcript_segments(data)
    prompt = _build_analysis_prompt(formatted_transcript, num_clips, max_duration)
    api_key = _resolve_api_key()

    client = genai.Client(api_key=api_key)
    gemini_models = _resolve_gemini_models(model)
    gemini_errors: list[str] = []

    for candidate_model in gemini_models:
        try:
            structured_result = _call_gemini_model(client, candidate_model, prompt)
            clips = _sanitize_clips(structured_result.clips, num_clips, max_duration)
            if target_cache is not None:
                _save_cached_clips(target_cache, clips)
            return clips
        except genai_errors.ClientError as exc:
            code = getattr(exc, "code", None)
            message = str(getattr(exc, "message", exc))
            if code in (401, 403):
                raise AnalysisError(
                    "Autentikasi Gemini API gagal. Periksa kembali GEMINI_API_KEY di file .env."
                ) from exc
            if code == 429:
                if _is_free_tier_zero_quota(message):
                    detail = (
                        f"{candidate_model}: tidak memiliki kuota Free Tier (HTTP 429, limit: 0)."
                    )
                else:
                    detail = f"{candidate_model}: kuota/rate limit tercapai (HTTP 429)."
                gemini_errors.append(detail)
                logger.warning("Gemini fallback triggered (%s)", detail)
                continue
            if code == 404:
                detail = f"{candidate_model}: model tidak tersedia (HTTP 404)."
                gemini_errors.append(detail)
                logger.warning("Gemini fallback triggered (%s)", detail)
                continue
            raise AnalysisError(
                f"Permintaan ke Gemini API ({candidate_model}) ditolak (HTTP {code}): {message}"
            ) from exc
        except genai_errors.ServerError as exc:
            code = getattr(exc, "code", None)
            detail = f"{candidate_model}: server tidak tersedia (HTTP {code})."
            gemini_errors.append(detail)
            logger.warning("Gemini fallback triggered (%s)", detail)
        except genai_errors.APIError as exc:
            detail = f"{candidate_model}: error Gemini API ({exc})."
            gemini_errors.append(detail)
            logger.warning("Gemini fallback triggered (%s)", detail)
        except OSError as exc:
            detail = f"{candidate_model}: gagal koneksi ({exc})."
            gemini_errors.append(detail)
            logger.warning("Gemini fallback triggered (%s)", detail)
        except AnalysisError as exc:
            detail = f"{candidate_model}: {exc}"
            gemini_errors.append(detail)
            logger.warning("Gemini fallback triggered (%s)", detail)

    summary = " | ".join(gemini_errors)

    if fallback_to_groq:
        groq_key = _resolve_groq_api_key()
        if groq_key is None:
            raise AnalysisError(
                f"Semua model Gemini gagal ({summary}). "
                "Fallback Groq dilewati karena GROQ_API_KEY belum dikonfigurasi di file .env."
            )

        logger.warning(
            "Semua model Gemini gagal (%s). Beralih ke fallback Groq (%s).",
            summary,
            GROQ_FALLBACK_MODEL,
        )
        try:
            groq_result = _analyze_with_groq(prompt, groq_key)
            clips = _sanitize_clips(groq_result.clips, num_clips, max_duration)
        except AnalysisError as groq_exc:
            raise AnalysisError(
                f"Semua model Gemini gagal ({summary}), dan fallback Groq gagal: {groq_exc}"
            ) from groq_exc

        if target_cache is not None:
            _save_cached_clips(target_cache, clips)
        return clips

    raise AnalysisError(f"Semua model Gemini gagal: {summary}")
