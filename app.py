"""Clipper Tools - Local Web App (Streamlit) untuk membuat draft klip vertikal 9:16."""

import html
import os
from pathlib import Path
from typing import Any

import streamlit as st

from config import (
    GEMINI_API_KEY,
    GROQ_API_KEY,
    INPUT_DIR,
    OUTPUT_DIR,
    SUBTITLE_PRESETS,
    TEMP_DIR,
    ensure_workspace_dirs,
)
from services.analyzer import (
    AnalysisError,
    PLACEHOLDER_GEMINI_API_KEY,
    analyze_transcript,
    load_transcript,
)
from services.media import (
    MediaProcessingError,
    build_safe_output_path,
    extract_audio,
    render_clip,
)
from services.subtitle import generate_ass_subtitle
from services.transcriber import (
    PLACEHOLDER_GROQ_API_KEY,
    TranscriptionError,
    transcribe_audio,
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
)
DEFAULT_PRESET_NAME: str = next(iter(SUBTITLE_PRESETS.keys()))


def _init_session_state() -> None:
    """Menginisialisasi state default aplikasi pada st.session_state."""
    st.session_state.setdefault("video_path", None)
    st.session_state.setdefault("transcript_data", None)
    st.session_state.setdefault("clips", [])
    st.session_state.setdefault("rendered_files", [])

    preset = SUBTITLE_PRESETS[DEFAULT_PRESET_NAME]
    st.session_state.setdefault("subtitle_preset_name", DEFAULT_PRESET_NAME)
    st.session_state.setdefault("sub_font_name", str(preset["font_name"]))
    st.session_state.setdefault("sub_font_size", int(preset["font_size"]))
    st.session_state.setdefault("sub_primary_color", str(preset["primary_color"]))
    st.session_state.setdefault("sub_highlight_color", str(preset["highlight_color"]))
    st.session_state.setdefault("sub_outline_color", str(preset["outline_color"]))
    st.session_state.setdefault("sub_margin_v", int(preset["margin_v"]))
    st.session_state.setdefault("sub_words_per_line", 4)
    st.session_state.setdefault("crop_mode", "center")


def _list_input_videos() -> list[Path]:
    """Mengambil daftar file video di workspace/input/ (terbaru dulu)."""
    if not INPUT_DIR.exists():
        return []
    videos = [
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(videos, key=lambda p: p.stat().st_mtime, reverse=True)


def _list_output_videos() -> list[Path]:
    """Mengambil daftar file .mp4 di workspace/output/ (terbaru dulu)."""
    if not OUTPUT_DIR.exists():
        return []
    videos = [
        path
        for path in OUTPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    ]
    return sorted(videos, key=lambda p: p.stat().st_mtime, reverse=True)


def _format_mmss(seconds: float) -> str:
    """Memformat detik ke MM:SS atau HH:MM:SS."""
    total_sec = max(0, int(round(float(seconds))))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _sync_style_from_preset() -> None:
    """Menyalin nilai preset subtitle terpilih ke widget kustomisasi sidebar."""
    preset_name = st.session_state.get("subtitle_preset_name", DEFAULT_PRESET_NAME)
    preset = SUBTITLE_PRESETS.get(preset_name, SUBTITLE_PRESETS[DEFAULT_PRESET_NAME])
    st.session_state["sub_font_name"] = str(preset["font_name"])
    st.session_state["sub_font_size"] = int(preset["font_size"])
    st.session_state["sub_primary_color"] = str(preset["primary_color"])
    st.session_state["sub_highlight_color"] = str(preset["highlight_color"])
    st.session_state["sub_outline_color"] = str(preset["outline_color"])
    st.session_state["sub_margin_v"] = int(preset["margin_v"])


def _clear_clip_selection_keys() -> None:
    """Menghapus semua key checkbox klip lama dari session state."""
    for key in list(st.session_state.keys()):
        if key.startswith("clip_selected_"):
            del st.session_state[key]


def _set_all_clip_selections(selected: bool) -> None:
    """Callback untuk mencentang atau mengosongkan semua kandidat klip."""
    clips = st.session_state.get("clips", [])
    for idx in range(len(clips)):
        st.session_state[f"clip_selected_{idx}"] = selected


def _reset_video_state(new_video_path: str | None) -> None:
    """Mereset state analisis & hasil render ketika video sumber berubah."""
    if new_video_path == st.session_state.get("video_path"):
        return
    st.session_state["video_path"] = new_video_path
    st.session_state["transcript_data"] = None
    st.session_state["clips"] = []
    st.session_state["rendered_files"] = []
    _clear_clip_selection_keys()


def _api_key_configured(env_name: str, config_value: str, placeholder: str) -> bool:
    """Mengecek apakah API key sudah diisi tanpa menampilkan nilainya."""
    value = (os.getenv(env_name) or config_value).strip()
    return bool(value) and value.lower() != placeholder.lower()


def _render_subtitle_preview(style: dict[str, Any]) -> None:
    """Menampilkan pratinjau visual sederhana style subtitle di sidebar."""
    font_name = html.escape(str(style["font_name"]))
    primary = html.escape(str(style["primary_color"]))
    highlight = html.escape(str(style["highlight_color"]))
    outline = html.escape(str(style["outline_color"]))
    preview_html = f"""
    <div style="
        background: #111827;
        border: 1px solid #374151;
        border-radius: 10px;
        padding: 14px 10px;
        text-align: center;
        font-family: '{font_name}', sans-serif;
        font-weight: 900;
        font-size: 18px;
        letter-spacing: 0.3px;
        line-height: 1.3;
        text-shadow:
            -1px -1px 0 {outline},
             1px -1px 0 {outline},
            -1px  1px 0 {outline},
             1px  1px 0 {outline};
        margin-top: 6px;
        margin-bottom: 10px;
    ">
        <span style="color: {primary};">CONTOH</span>
        <span style="color: {highlight};">KATA</span>
        <span style="color: {primary};">AKTIF</span>
        <span style="color: {primary};">DISINI</span>
    </div>
    """
    st.markdown(preview_html, unsafe_allow_html=True)


def _render_sidebar() -> dict[str, Any]:
    """Merender sidebar pengaturan analisis, style subtitle, dan render FFmpeg."""
    with st.sidebar:
        st.header("⚙️ Pengaturan")

        st.subheader("Analisis AI")
        num_clips = st.slider(
            "Jumlah Kandidat Klip",
            min_value=5,
            max_value=10,
            value=5,
            help="Jumlah momen terbaik yang diminta ke AI (5–10).",
        )
        fallback_to_groq = st.checkbox(
            "Fallback otomatis ke Groq LLM",
            value=True,
            help="Beralih ke Groq (llama-3.3-70b-versatile) bila semua model Gemini gagal.",
        )
        force_refresh = st.checkbox(
            "Paksa analisis ulang (abaikan cache)",
            value=False,
            help="Abaikan cache JSON kandidat klip sebelumnya dan panggil AI ulang.",
        )

        st.divider()
        st.subheader("Style Subtitle")
        preset_name = st.selectbox(
            "Preset Style",
            options=list(SUBTITLE_PRESETS.keys()),
            key="subtitle_preset_name",
            on_change=_sync_style_from_preset,
        )

        font_name = st.text_input("Nama Font", key="sub_font_name")
        font_size = st.slider("Ukuran Font", min_value=36, max_value=100, key="sub_font_size")

        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            primary_color = st.color_picker("Dasar", key="sub_primary_color")
        with col_c2:
            highlight_color = st.color_picker("Aktif", key="sub_highlight_color")
        with col_c3:
            outline_color = st.color_picker("Outline", key="sub_outline_color")

        margin_v = st.slider(
            "Posisi Vertikal (MarginV)",
            min_value=80,
            max_value=500,
            key="sub_margin_v",
            help="Jarak teks subtitle dari tepi bawah video 1080x1920.",
        )
        words_per_line = st.slider(
            "Kata per Baris",
            min_value=3,
            max_value=5,
            key="sub_words_per_line",
        )

        style: dict[str, Any] = {
            "font_name": font_name.strip() or str(SUBTITLE_PRESETS[preset_name]["font_name"]),
            "font_size": int(font_size),
            "primary_color": primary_color,
            "highlight_color": highlight_color,
            "outline_color": outline_color,
            "margin_v": int(margin_v),
        }
        st.caption("Preview Warna & Font")
        _render_subtitle_preview(style)

        st.divider()
        st.subheader("Render Video")
        ffmpeg_preset = st.selectbox(
            "Preset FFmpeg (x264)",
            options=["veryfast", "ultrafast", "fast"],
            index=0,
            help="veryfast direkomendasikan untuk CPU i5-1035G1.",
        )
        overwrite_output = st.checkbox(
            "Timpa file jika nama sama",
            value=False,
            help="Jika mati, file duplikat otomatis disimpan dengan akhiran _2, _3, dst.",
        )

        st.divider()
        with st.expander("Status Workspace & API"):
            groq_ok = _api_key_configured(
                "GROQ_API_KEY", GROQ_API_KEY, PLACEHOLDER_GROQ_API_KEY
            )
            gemini_ok = _api_key_configured(
                "GEMINI_API_KEY", GEMINI_API_KEY, PLACEHOLDER_GEMINI_API_KEY
            )
            st.write(f"GROQ_API_KEY: {'✅ Terdeteksi' if groq_ok else '❌ Belum diisi'}")
            st.write(f"GEMINI_API_KEY: {'✅ Terdeteksi' if gemini_ok else '❌ Belum diisi'}")
            st.caption(f"Input: `{INPUT_DIR}`")
            st.caption(f"Temp: `{TEMP_DIR}`")
            st.caption(f"Output: `{OUTPUT_DIR}`")

    return {
        "preset_name": preset_name,
        "num_clips": int(num_clips),
        "fallback_to_groq": bool(fallback_to_groq),
        "force_refresh": bool(force_refresh),
        "style": style,
        "words_per_line": int(words_per_line),
        "ffmpeg_preset": ffmpeg_preset,
        "overwrite_output": bool(overwrite_output),
    }


def _render_video_selector(num_clips: int) -> Path | None:
    """Merender bagian 1: pemilihan file video lokal dari workspace/input atau path manual."""
    st.subheader("1. Pilih Video Sumber")
    source_mode = st.radio(
        "Sumber Video",
        options=["Pilih dari workspace/input/", "Masukkan path lokal manual"],
        horizontal=True,
        label_visibility="collapsed",
    )

    selected_video: Path | None = None

    if source_mode == "Pilih dari workspace/input/":
        col_sel, col_ref = st.columns([5, 1])
        with col_ref:
            if st.button("🔄 Refresh", width="stretch"):
                st.rerun()

        input_videos = _list_input_videos()
        with col_sel:
            if not input_videos:
                st.info(
                    f"Belum ada file video di `{INPUT_DIR}`. "
                    "Salin file video (.mp4/.mkv/.mov) ke folder tersebut atau gunakan opsi path manual."
                )
            else:
                labels = {
                    f"{p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)": p
                    for p in input_videos
                }
                chosen_label = st.selectbox(
                    "File Video di workspace/input/",
                    options=list(labels.keys()),
                    label_visibility="collapsed",
                )
                selected_video = labels[chosen_label]
    else:
        raw_path = st.text_input(
            "Path File Video Lokal",
            placeholder=r"Contoh: D:\Videos\podcast_panjang.mp4",
            help="Masukkan path file lokal langsung agar tidak menduplikasi file besar lewat browser.",
        ).strip()
        if raw_path:
            cleaned = raw_path.strip('"').strip("'")
            candidate = Path(cleaned)
            if candidate.exists() and candidate.is_file():
                selected_video = candidate
            else:
                st.error(f"File video tidak ditemukan atau bukan file valid: `{cleaned}`")

    _reset_video_state(str(selected_video.resolve()) if selected_video is not None else None)

    if selected_video is not None:
        size_mb = selected_video.stat().st_size / (1024 * 1024)
        transcript_cache = TEMP_DIR / f"{selected_video.stem}_transcript.json"
        clips_cache = TEMP_DIR / f"{selected_video.stem}_clips_{num_clips}.json"
        cache_badges = []
        if transcript_cache.is_file():
            cache_badges.append("cache transkrip tersedia")
        if clips_cache.is_file():
            cache_badges.append(f"cache {num_clips} klip tersedia")
        badge_text = f" • {' & '.join(cache_badges)}" if cache_badges else ""
        st.caption(f"📄 **{selected_video.name}** ({size_mb:.1f} MB){badge_text}")

    return selected_video


def _run_analysis_pipeline(selected_video: Path, settings: dict[str, Any]) -> None:
    """Menjalankan pipeline ekstrak audio -> transkripsi Groq -> analisis klip AI."""
    audio_path = TEMP_DIR / f"{selected_video.stem}.mp3"
    transcript_cache = TEMP_DIR / f"{selected_video.stem}_transcript.json"
    num_clips = settings["num_clips"]
    clips_cache = TEMP_DIR / f"{selected_video.stem}_clips_{num_clips}.json"

    with st.status("Memulai proses ekstrak & analisis AI...", expanded=True) as status:
        try:
            if transcript_cache.is_file():
                st.write(
                    f"ℹ️ Cache transkrip ditemukan (`{transcript_cache.name}`), melewati ekstraksi audio."
                )
            else:
                st.write("1/3 Mengekstrak audio ringan (.mp3 mono 16kHz 32k) dengan FFmpeg...")
                audio_path = extract_audio(selected_video, audio_path)
                audio_mb = audio_path.stat().st_size / (1024 * 1024)
                st.write(f"✅ Audio siap: `{audio_path.name}` ({audio_mb:.2f} MB)")

            st.write("2/3 Memproses transkripsi word-level via Groq Whisper...")
            transcript_data = transcribe_audio(
                audio_path,
                cache_json_path=transcript_cache,
            )
            st.session_state["transcript_data"] = transcript_data
            word_count = len(transcript_data.get("words", []))
            seg_count = len(transcript_data.get("segments", []))
            st.write(f"✅ Transkrip siap: {word_count} kata, {seg_count} segmen.")

            st.write(f"3/3 Menganalisis {num_clips} kandidat klip terbaik dengan AI...")
            clips = analyze_transcript(
                transcript_data,
                num_clips=num_clips,
                cache_json_path=clips_cache,
                fallback_to_groq=settings["fallback_to_groq"],
                force_refresh=settings["force_refresh"],
            )
            st.session_state["clips"] = clips
            _clear_clip_selection_keys()
            for idx in range(len(clips)):
                st.session_state[f"clip_selected_{idx}"] = idx == 0

            status.update(
                label=f"Analisis selesai! Ditemukan {len(clips)} kandidat klip.",
                state="complete",
                expanded=False,
            )
        except (
            FileNotFoundError,
            ValueError,
            MediaProcessingError,
            TranscriptionError,
            AnalysisError,
        ) as exc:
            status.update(label="Proses analisis gagal.", state="error", expanded=True)
            st.error(str(exc))
        except Exception as exc:
            status.update(label="Terjadi kesalahan tak terduga.", state="error", expanded=True)
            st.error(f"Error tak terduga: {exc}")


def _render_clip_selection_and_render(
    selected_video: Path | None,
    settings: dict[str, Any],
) -> None:
    """Merender bagian 3: kurasi kandidat klip, pilih klip, dan jalankan render FFmpeg."""
    clips: list[dict[str, Any]] = st.session_state.get("clips", [])
    if not clips:
        return

    st.divider()
    st.subheader(f"3. Kurasi & Render Kandidat Klip ({len(clips)} klip)")

    col_all, col_none, _ = st.columns([1.3, 1.5, 5])
    with col_all:
        st.button(
            "Pilih Semua",
            on_click=_set_all_clip_selections,
            args=(True,),
            width="stretch",
        )
    with col_none:
        st.button(
            "Kosongkan Pilihan",
            on_click=_set_all_clip_selections,
            args=(False,),
            width="stretch",
        )

    selected_items: list[tuple[int, dict[str, Any]]] = []
    for idx, clip in enumerate(clips):
        checkbox_key = f"clip_selected_{idx}"
        st.session_state.setdefault(checkbox_key, idx == 0)

        start_t = float(clip["start_time"])
        end_t = float(clip["end_time"])
        dur = max(0.0, end_t - start_t)

        with st.container(border=True):
            checked = st.checkbox(
                f"#{idx + 1} — {clip['title']}",
                key=checkbox_key,
            )
            st.caption(
                f"⏱️ {_format_mmss(start_t)} – {_format_mmss(end_t)} "
                f"(durasi {dur:.1f} detik)"
            )
            with st.expander("Lihat alasan AI & detail timestamp"):
                st.write(clip["reason"])
                st.caption(
                    f"Start: `{start_t:.2f}s` | End: `{end_t:.2f}s` | Durasi: `{dur:.2f}s`"
                )

            if checked:
                selected_items.append((idx, clip))

    crop_mode = st.radio(
        "Mode Crop 9:16",
        options=["center", "face_track"],
        format_func=lambda m: (
            "Center Crop" if m == "center" else "Auto Face-Tracking (Podcast/Solo)"
        ),
        horizontal=True,
        key="crop_mode",
    )
    if crop_mode == "face_track":
        st.caption(
            "Melacak wajah & pembicara aktif (mulut bergerak) otomatis dengan scene-cut snap & smoothing. "
            "Saat pertama kali dijalankan, model MediaPipe FaceLandmarker (~3.7 MB) akan diunduh otomatis ke `workspace/temp/models/`."
        )

    render_disabled = selected_video is None or not selected_items
    if st.button(
        f"🎬 Render Klip Terpilih ({len(selected_items)})",
        type="primary",
        width="stretch",
        disabled=render_disabled,
    ):
        assert selected_video is not None
        _run_render_batch(selected_video, selected_items, settings, crop_mode)


def _run_render_batch(
    selected_video: Path,
    selected_items: list[tuple[int, dict[str, Any]]],
    settings: dict[str, Any],
    crop_mode: str = "center",
) -> None:
    """Membuat file .ass dan merender semua klip terpilih ke workspace/output/."""
    transcript_data: dict[str, Any] | None = st.session_state.get("transcript_data")
    if transcript_data is None:
        transcript_cache = TEMP_DIR / f"{selected_video.stem}_transcript.json"
        if transcript_cache.is_file():
            try:
                transcript_data = load_transcript(transcript_cache)
                st.session_state["transcript_data"] = transcript_data
            except (FileNotFoundError, ValueError, AnalysisError) as exc:
                st.error(f"Gagal memuat transkrip untuk subtitle: {exc}")
                return
        else:
            st.error(
                "Data transkrip tidak tersedia. Jalankan tombol 'Ekstrak & Analisis AI' terlebih dahulu."
            )
            return

    words: list[dict[str, Any]] = transcript_data.get("words", [])
    total = len(selected_items)
    progress_bar = st.progress(0.0, text="Menyiapkan render klip...")
    status_box = st.empty()

    succeeded = 0
    failed = 0

    for step, (orig_idx, clip) in enumerate(selected_items, start=1):
        title = str(clip["title"])
        start_t = float(clip["start_time"])
        end_t = float(clip["end_time"])
        status_box.info(f"[{step}/{total}] Merender: **{title}**...")

        try:
            ass_path = build_safe_output_path(
                TEMP_DIR,
                title,
                prefix=f"clip_{orig_idx + 1:02d}",
                ext=".ass",
                overwrite=True,
            )
            generate_ass_subtitle(
                words,
                start_t,
                end_t,
                ass_path,
                settings["style"],
                words_per_line=settings["words_per_line"],
            )

            mp4_path = build_safe_output_path(
                OUTPUT_DIR,
                title,
                prefix=f"clip_{orig_idx + 1:02d}",
                ext=".mp4",
                overwrite=settings["overwrite_output"],
            )
            rendered_path = render_clip(
                selected_video,
                mp4_path,
                start_t,
                end_t,
                ass_path,
                crop_mode=crop_mode,
                preset=settings["ffmpeg_preset"],
                overwrite=settings["overwrite_output"],
            )

            crop_label = (
                "Auto Face-Tracking" if crop_mode == "face_track" else "Center Crop"
            )
            st.session_state["rendered_files"].insert(
                0,
                {
                    "title": title,
                    "path": str(rendered_path),
                    "start_time": start_t,
                    "end_time": end_t,
                    "preset_name": settings["preset_name"],
                    "crop_label": crop_label,
                },
            )
            succeeded += 1
        except (FileNotFoundError, ValueError, MediaProcessingError, OSError) as exc:
            failed += 1
            st.error(f"Gagal merender klip #{orig_idx + 1} (**{title}**): {exc}")

        progress_bar.progress(step / total, text=f"Selesai memproses {step}/{total} klip.")

    status_box.empty()
    if failed == 0:
        st.success(f"✅ Berhasil merender {succeeded} klip ke `{OUTPUT_DIR}`.")
    elif succeeded > 0:
        st.warning(f"Selesai dengan {succeeded} klip berhasil dan {failed} klip gagal.")
    else:
        st.error("Semua klip terpilih gagal dirender. Periksa pesan error di atas.")


def _render_gallery() -> None:
    """Merender bagian 4: galeri preview hasil render sesi ini dan output sebelumnya."""
    rendered_files: list[dict[str, Any]] = st.session_state.get("rendered_files", [])
    existing_outputs = _list_output_videos()

    if not rendered_files and not existing_outputs:
        return

    st.divider()
    st.subheader("4. Preview Hasil Render")

    if rendered_files:
        for row_start in range(0, len(rendered_files), 3):
            row_items = rendered_files[row_start : row_start + 3]
            cols = st.columns(3)
            for col, item in zip(cols, row_items):
                with col:
                    video_file = Path(item["path"])
                    dur = max(0.0, float(item["end_time"]) - float(item["start_time"]))
                    st.markdown(f"**{item['title']}**")
                    crop_info = item.get("crop_label", "Center Crop")
                    st.caption(
                        f"⏱️ {dur:.1f}s • Style: {item['preset_name']} • {crop_info}"
                    )
                    if video_file.is_file():
                        st.video(str(video_file))
                        size_mb = video_file.stat().st_size / (1024 * 1024)
                        st.caption(f"Ukuran: {size_mb:.2f} MB")
                        st.code(str(video_file), language=None)
                    else:
                        st.warning(f"File tidak ditemukan: `{video_file}`")

    if existing_outputs:
        session_paths = {str(Path(item["path"]).resolve()) for item in rendered_files}
        previous_outputs = [
            p for p in existing_outputs if str(p.resolve()) not in session_paths
        ]
        if previous_outputs:
            with st.expander(
                f"📂 File Output Sebelumnya di workspace/output/ ({len(previous_outputs)} file)"
            ):
                for row_start in range(0, len(previous_outputs), 3):
                    row_paths = previous_outputs[row_start : row_start + 3]
                    cols = st.columns(3)
                    for col, path in zip(cols, row_paths):
                        with col:
                            size_mb = path.stat().st_size / (1024 * 1024)
                            st.markdown(f"**{path.name}**")
                            st.caption(f"Ukuran: {size_mb:.2f} MB")
                            st.video(str(path))
                            st.code(str(path), language=None)


def main() -> None:
    """Entry point utama aplikasi Streamlit Clipper Tools."""
    st.set_page_config(page_title="Clipper Tools", page_icon="🎬", layout="wide")
    ensure_workspace_dirs()
    _init_session_state()

    settings = _render_sidebar()

    st.title("🎬 Clipper Tools")
    st.caption(
        "Ubah video panjang menjadi draft klip vertikal 9:16 dengan subtitle dinamis per kata (v0.1)."
    )

    selected_video = _render_video_selector(settings["num_clips"])

    st.divider()
    st.subheader("2. Ekstrak & Analisis AI")
    if st.button(
        "🚀 Ekstrak & Analisis AI",
        type="primary",
        width="stretch",
        disabled=selected_video is None,
    ):
        assert selected_video is not None
        _run_analysis_pipeline(selected_video, settings)

    _render_clip_selection_and_render(selected_video, settings)
    _render_gallery()


if __name__ == "__main__":
    main()
