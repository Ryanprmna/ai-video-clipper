"""Generator subtitle dinamis format .ass dengan highlight aktif per kata."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import SUBTITLE_PRESETS, ensure_workspace_dirs

PLAY_RES_X: int = 1080
PLAY_RES_Y: int = 1920
DEFAULT_WORDS_PER_LINE: int = 4
LINE_BREAK_PAUSE_SEC: float = 0.8
MAX_BRIDGE_GAP_SEC: float = 0.5
MIN_WORD_DURATION_SEC: float = 0.05
SENTENCE_ENDINGS: tuple[str, ...] = (".", "!", "?")

DEFAULT_STYLE: dict[str, Any] = dict(SUBTITLE_PRESETS["Hormozi Yellow"])


@dataclass(frozen=True)
class _TimedWord:
    """Representasi internal satu kata dengan timestamp relatif terhadap awal klip."""

    text: str
    start: float
    end: float


def _parse_hex_rgb(hex_color: str) -> tuple[str, str, str]:
    """Memvalidasi dan memecah warna Hex (#RRGGBB atau #RGB) menjadi (RR, GG, BB)."""
    if not isinstance(hex_color, str):
        raise ValueError(f"Warna Hex harus berupa string, diterima: {type(hex_color).__name__}")

    cleaned = hex_color.strip().lstrip("#").upper()
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)

    if len(cleaned) != 6 or any(ch not in "0123456789ABCDEF" for ch in cleaned):
        raise ValueError(
            f"Format warna Hex tidak valid: '{hex_color}'. Gunakan format '#RRGGBB' (misal '#FFD700')."
        )

    return cleaned[0:2], cleaned[2:4], cleaned[4:6]


def hex_to_ass_color(hex_color: str, alpha: str = "00") -> str:
    """Mengonversi warna Hex `#RRGGBB` ke format style `.ass` (`&HAABBGGRR`)."""
    red, green, blue = _parse_hex_rgb(hex_color)
    alpha_clean = str(alpha).strip().upper()
    if len(alpha_clean) != 2 or any(ch not in "0123456789ABCDEF" for ch in alpha_clean):
        raise ValueError(
            f"Nilai alpha ASS tidak valid: '{alpha}'. Gunakan 2 digit hex (misal '00')."
        )
    return f"&H{alpha_clean}{blue}{green}{red}"


def hex_to_ass_inline_color(hex_color: str) -> str:
    """Mengonversi warna Hex `#RRGGBB` ke format tag inline `.ass` (`&HBBGGRR&`)."""
    red, green, blue = _parse_hex_rgb(hex_color)
    return f"&H{blue}{green}{red}&"


def format_ass_timestamp(seconds: float) -> str:
    """Mengonversi detik ke format timestamp ASS `H:MM:SS.cs` tanpa overflow `.100`."""
    total_cs = max(0, int(round(float(seconds) * 100)))
    total_seconds, centiseconds = divmod(total_cs, 100)
    total_minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _escape_ass_text(text: str) -> str:
    """Mengamankan karakter khusus ASS dan merapikan spasi."""
    collapsed = " ".join(text.split())
    return (
        collapsed.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def _safe_float(value: Any) -> float | None:
    """Mengonversi nilai ke float secara aman, atau None jika tidak valid."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_clip_words(
    words: list[dict[str, Any]],
    start_time: float,
    end_time: float,
) -> list[_TimedWord]:
    """Memfilter kata dalam rentang klip dan menggeser timestamp mulai dari 0.0."""
    clip_duration = end_time - start_time
    extracted: list[_TimedWord] = []

    for item in words:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("word", "")).strip()
        w_start = _safe_float(item.get("start"))
        w_end = _safe_float(item.get("end"))
        if not raw_text or w_start is None or w_end is None:
            continue
        if not (start_time <= w_start <= end_time):
            continue

        escaped_text = _escape_ass_text(raw_text)
        if not escaped_text:
            continue

        rel_start = max(0.0, w_start - start_time)
        if rel_start >= clip_duration:
            continue
        rel_end = min(clip_duration, max(rel_start + MIN_WORD_DURATION_SEC, w_end - start_time))
        extracted.append(_TimedWord(text=escaped_text, start=rel_start, end=rel_end))

    extracted.sort(key=lambda w: (w.start, w.end))
    return extracted


def _group_words_into_lines(
    timed_words: list[_TimedWord],
    words_per_line: int,
) -> list[list[_TimedWord]]:
    """Mengelompokkan kata menjadi baris pendek 3-5 kata yang nyaman di layar vertikal."""
    lines: list[list[_TimedWord]] = []
    current_line: list[_TimedWord] = []

    for idx, word in enumerate(timed_words):
        current_line.append(word)
        is_last = idx == len(timed_words) - 1
        if is_last:
            break

        next_word = timed_words[idx + 1]
        pause_gap = next_word.start - word.end
        ends_sentence = word.text.endswith(SENTENCE_ENDINGS) and len(current_line) >= 2

        if len(current_line) >= words_per_line or pause_gap > LINE_BREAK_PAUSE_SEC or ends_sentence:
            lines.append(current_line)
            current_line = []

    if current_line:
        lines.append(current_line)

    return lines


def _build_dialogue_events(
    lines: list[list[_TimedWord]],
    primary_inline: str,
    highlight_inline: str,
) -> list[str]:
    """Menyusun Dialogue events dengan highlight kata aktif tanpa timestamp bertumpuk."""
    events: list[str] = []

    for line_idx, line in enumerate(lines):
        next_line_start: float | None = (
            lines[line_idx + 1][0].start if line_idx + 1 < len(lines) else None
        )

        for word_idx, active_word in enumerate(line):
            event_start = active_word.start
            event_end = active_word.end

            if word_idx + 1 < len(line):
                next_word_start = line[word_idx + 1].start
                gap = next_word_start - event_end
                if 0.0 <= gap <= MAX_BRIDGE_GAP_SEC:
                    event_end = next_word_start
                else:
                    event_end = min(event_end, next_word_start)
            elif next_line_start is not None:
                event_end = min(event_end, next_line_start)

            if event_end <= event_start:
                continue

            parts: list[str] = []
            for idx, word in enumerate(line):
                if idx == word_idx:
                    parts.append(f"{{\\c{highlight_inline}}}{word.text}{{\\c{primary_inline}}}")
                else:
                    parts.append(word.text)

            dialogue_text = " ".join(parts)
            start_str = format_ass_timestamp(event_start)
            end_str = format_ass_timestamp(event_end)
            events.append(
                f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{dialogue_text}"
            )

    return events


def generate_ass_subtitle(
    words: list[dict[str, Any]],
    start_time: float,
    end_time: float,
    output_ass_path: Path | str,
    style: dict[str, Any] | None = None,
    *,
    words_per_line: int = DEFAULT_WORDS_PER_LINE,
) -> Path:
    """Membuat file subtitle `.ass` vertikal (1080x1920) dengan highlight per kata.

    Args:
        words: List kata dari transkrip Groq (`[{"word": ..., "start": ..., "end": ...}]`).
        start_time: Waktu mulai klip dalam detik (>= 0).
        end_time: Waktu selesai klip dalam detik (> start_time).
        output_ass_path: Path file `.ass` tujuan.
        style: Dictionary style subtitle (opsional; field kosong jatuh ke preset default).
        words_per_line: Maksimal jumlah kata per baris (1-10, default 4).

    Returns:
        Path ke file `.ass` yang dihasilkan.

    Raises:
        ValueError: Jika rentang waktu, `words`, `words_per_line`, atau warna Hex tidak valid.
        OSError: Jika file `.ass` gagal ditulis.
    """
    if not isinstance(words, list):
        raise ValueError("words harus berupa list of dict berisi key word, start, dan end.")

    start_val = float(start_time)
    end_val = float(end_time)
    if start_val < 0:
        raise ValueError(f"start_time tidak boleh negatif (diterima: {start_time}).")
    if end_val <= start_val:
        raise ValueError(
            f"end_time ({end_time}) harus lebih besar dari start_time ({start_time})."
        )

    if isinstance(words_per_line, bool) or not isinstance(words_per_line, int):
        raise ValueError("words_per_line harus berupa bilangan bulat antara 1 sampai 10.")
    if not (1 <= words_per_line <= 10):
        raise ValueError(
            f"words_per_line harus berada dalam rentang 1-10 (diterima: {words_per_line})."
        )

    merged_style = dict(DEFAULT_STYLE)
    if style is not None:
        if not isinstance(style, dict):
            raise ValueError("style harus berupa dict atau None.")
        for key, value in style.items():
            if value is not None:
                merged_style[key] = value

    font_name = str(merged_style["font_name"]).strip() or str(DEFAULT_STYLE["font_name"])
    font_size = int(merged_style["font_size"])
    margin_v = int(merged_style["margin_v"])
    primary_color_hex = str(merged_style["primary_color"])
    highlight_color_hex = str(merged_style["highlight_color"])
    outline_color_hex = str(merged_style["outline_color"])

    primary_ass = hex_to_ass_color(primary_color_hex)
    secondary_ass = hex_to_ass_color(highlight_color_hex)
    outline_ass = hex_to_ass_color(outline_color_hex)
    back_ass = "&H80000000"

    primary_inline = hex_to_ass_inline_color(primary_color_hex)
    highlight_inline = hex_to_ass_inline_color(highlight_color_hex)

    timed_words = _extract_clip_words(words, start_val, end_val)
    lines = _group_words_into_lines(timed_words, words_per_line)
    dialogue_events = _build_dialogue_events(lines, primary_inline, highlight_inline)

    header_lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {PLAY_RES_X}",
        f"PlayResY: {PLAY_RES_Y}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Default,{font_name},{font_size},{primary_ass},{secondary_ass},"
            f"{outline_ass},{back_ass},-1,0,0,0,100,100,0,0,1,5,2,2,60,60,{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    content = "\n".join(header_lines + dialogue_events) + "\n"

    ensure_workspace_dirs()
    target_path = Path(output_ass_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(content, encoding="utf-8", newline="\n")
    return target_path
