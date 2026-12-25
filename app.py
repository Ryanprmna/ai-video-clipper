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
from services.youtube import (
    YouTubeDownloadError,
    download_audio_only,
    download_video_segments,
    extract_youtube_id,
    get_video_info,
    validate_youtube_url,
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
)
DEFAULT_PRESET_NAME: str = next(iter(SUBTITLE_PRESETS.keys()))


def _init_session_state() -> None:
    """Menginisialisasi state default aplikasi pada st.session_state."""
    st.session_state.setdefault("source_key", None)
    st.session_state.setdefault("video_path", None)
    st.session_state.setdefault("input_source_mode", "File Lokal")
    st.session_state.setdefault("youtube_url", "")
    st.session_state.setdefault("youtube_cookies_path", "")
    st.session_state.setdefault("youtube_info", None)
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


def _reset_source_state(
    new_source_key: str | None,
    *,
    new_video_path: str | None = None,
) -> None:
    """Mereset state analisis & hasil render ketika sumber video berubah."""
    if new_source_key == st.session_state.get("source_key"):
        st.session_state["video_path"] = new_video_path
        return
    st.session_state["source_key"] = new_source_key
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


def _render_video_selector(num_clips: int) -> dict[str, Any]:
    """Merender bagian 1: pemilihan sumber input (File Lokal atau Link YouTube)."""
    st.subheader("1. Pilih Video Sumber")
    input_mode = st.radio(
        "Sumber Input",
        options=["File Lokal", "Link YouTube"],
        horizontal=True,
        key="input_source_mode",
        label_visibility="collapsed",
    )

    if input_mode == "File Lokal":
        source_mode = st.radio(
            "Lokasi File Lokal",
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

        resolved_local = str(selected_video.resolve()) if selected_video is not None else None
        _reset_source_state(
            f"local:{resolved_local}" if resolved_local else None,
            new_video_path=resolved_local,
        )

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

        return {
            "mode": "local",
            "ready": selected_video is not None,
            "local_path": selected_video,
            "youtube_url": None,
            "youtube_info": None,
        }

    # Mode Link YouTube
    col_url, col_check = st.columns([5, 1.3])
    with col_url:
        raw_url = st.text_input(
            "Link YouTube",
            placeholder="https://www.youtube.com/watch?v=... atau https://youtu.be/...",
            key="youtube_url",
            label_visibility="collapsed",
        ).strip()
    with col_check:
        check_clicked = st.button("🔍 Cek Video", width="stretch")

    with st.expander("🍪 Autentikasi YouTube (Opsional — jika muncul 'not a bot')"):
        raw_cookies = st.text_input(
            "Path file cookies.txt (opsional)",
            key="youtube_cookies_path",
            placeholder=r"Contoh: D:\cookies\youtube_cookies.txt",
            help="Ekspor cookies YouTube dalam format Netscape (.txt) jika YouTube meminta verifikasi anti-bot.",
        ).strip()
    cookies_file: str | None = raw_cookies or None

    valid_url: str | None = None
    video_id: str | None = None
    if raw_url:
        try:
            valid_url = validate_youtube_url(raw_url)
            video_id = extract_youtube_id(valid_url)
        except ValueError as exc:
            st.error(str(exc))

    yt_info: dict[str, Any] | None = st.session_state.get("youtube_info")
    if yt_info is not None and yt_info.get("id") != video_id:
        yt_info = None
        st.session_state["youtube_info"] = None

    if check_clicked:
        if not valid_url:
            if not raw_url:
                st.warning("Masukkan link YouTube terlebih dahulu.")
        else:
            with st.spinner("Mengambil metadata video YouTube..."):
                try:
                    fetched = get_video_info(valid_url, cookies_file=cookies_file)
                    fetched["input_url"] = valid_url
                    st.session_state["youtube_info"] = fetched
                    yt_info = fetched
                    video_id = str(fetched["id"])
                except (FileNotFoundError, ValueError, YouTubeDownloadError) as exc:
                    st.session_state["youtube_info"] = None
                    yt_info = None
                    st.error(str(exc))

    _reset_source_state(
        f"yt:{video_id}" if video_id else None,
        new_video_path=None,
    )

    if yt_info is not None:
        col_thumb, col_meta = st.columns([1.4, 3.6])
        with col_thumb:
            if yt_info.get("thumbnail"):
                st.image(yt_info["thumbnail"], width="stretch")
        with col_meta:
            st.markdown(f"**{yt_info['title']}**")
            meta_parts = []
            if yt_info.get("channel"):
                meta_parts.append(yt_info["channel"])
            if yt_info.get("duration", 0) > 0:
                meta_parts.append(f"⏱️ {_format_mmss(yt_info['duration'])}")
            if meta_parts:
                st.caption(" • ".join(meta_parts))

            stem = f"yt_{yt_info['id']}"
            transcript_cache = TEMP_DIR / f"{stem}_transcript.json"
            clips_cache = TEMP_DIR / f"{stem}_clips_{num_clips}.json"
            cache_badges = []
            if transcript_cache.is_file():
                cache_badges.append("cache transkrip tersedia")
            if clips_cache.is_file():
                cache_badges.append(f"cache {num_clips} klip tersedia")
            if cache_badges:
                st.caption(f"💾 {' & '.join(cache_badges)}")
    elif valid_url:
        st.caption(
            "💡 Klik **Cek Video** untuk melihat judul & thumbnail, atau langsung klik **Proses & Analisis AI**."
        )

    return {
        "mode": "youtube",
        "ready": valid_url is not None,
        "local_path": None,
        "youtube_url": valid_url,
        "youtube_info": yt_info,
        "cookies_file": cookies_file,
    }


def _run_analysis_pipeline(source_ctx: dict[str, Any], settings: dict[str, Any]) -> None:
    """Menjalankan pipeline (ekstrak/unduh audio ringan -> Groq Whisper -> analisis klip AI)."""
    num_clips = settings["num_clips"]

    with st.status("Memulai proses & analisis AI...", expanded=True) as status:
        try:
            if source_ctx["mode"] == "local":
                selected_video: Path = source_ctx["local_path"]
                audio_path = TEMP_DIR / f"{selected_video.stem}.mp3"
                transcript_cache = TEMP_DIR / f"{selected_video.stem}_transcript.json"
                clips_cache = TEMP_DIR / f"{selected_video.stem}_clips_{num_clips}.json"

                if transcript_cache.is_file():
                    st.write(
                        f"ℹ️ Cache transkrip ditemukan (`{transcript_cache.name}`), melewati ekstraksi audio."
                    )
                else:
                    st.write(
                        "1/3 Mengekstrak audio ringan (.mp3 mono 16kHz 32k) dengan FFmpeg..."
                    )
                    audio_path = extract_audio(selected_video, audio_path)
                    audio_mb = audio_path.stat().st_size / (1024 * 1024)
                    st.write(f"✅ Audio siap: `{audio_path.name}` ({audio_mb:.2f} MB)")
            else:
                yt_url: str = source_ctx["youtube_url"]
                yt_info: dict[str, Any] | None = source_ctx["youtube_info"]
                cookies_file: str | None = source_ctx.get("cookies_file")
                if yt_info is None:
                    st.write("ℹ️ Mengambil metadata video YouTube...")
                    yt_info = get_video_info(yt_url, cookies_file=cookies_file)
                    yt_info["input_url"] = yt_url
                    st.session_state["youtube_info"] = yt_info
                    st.session_state["source_key"] = f"yt:{yt_info['id']}"

                stem = f"yt_{yt_info['id']}"
                audio_path = TEMP_DIR / f"{stem}.mp3"
                transcript_cache = TEMP_DIR / f"{stem}_transcript.json"
                clips_cache = TEMP_DIR / f"{stem}_clips_{num_clips}.json"

                if transcript_cache.is_file():
                    st.write(
                        f"ℹ️ Cache transkrip ditemukan (`{transcript_cache.name}`), melewati unduhan audio."
                    )
                else:
                    st.write(
                        f"1/3 Mengunduh audio saja dari **{yt_info['title']}** (tanpa video penuh)..."
                    )
                    audio_path = download_audio_only(
                        yt_url,
                        audio_path,
                        cookies_file=cookies_file,
                    )
                    audio_mb = audio_path.stat().st_size / (1024 * 1024)
                    st.write(f"✅ Audio ringan siap: `{audio_path.name}` ({audio_mb:.2f} MB)")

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
            YouTubeDownloadError,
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
    source_ctx: dict[str, Any],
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

    render_disabled = (not source_ctx["ready"]) or (not selected_items)
    if st.button(
        f"🎬 Render Klip Terpilih ({len(selected_items)})",
        type="primary",
        width="stretch",
        disabled=render_disabled,
    ):
        _run_render_batch(source_ctx, selected_items, settings, crop_mode)


def _run_render_batch(
    source_ctx: dict[str, Any],
    selected_items: list[tuple[int, dict[str, Any]]],
    settings: dict[str, Any],
    crop_mode: str = "center",
) -> None:
    """Membuat file .ass dan merender semua klip terpilih ke workspace/output/."""
    is_youtube = source_ctx["mode"] == "youtube"
    yt_url: str | None = source_ctx.get("youtube_url")
    yt_info: dict[str, Any] | None = source_ctx.get("youtube_info")
    local_video: Path | None = source_ctx.get("local_path")

    if is_youtube:
        video_id = str(yt_info["id"]) if yt_info else "youtube"
        transcript_cache = TEMP_DIR / f"yt_{video_id}_transcript.json"
    else:
        assert local_video is not None
        transcript_cache = TEMP_DIR / f"{local_video.stem}_transcript.json"

    transcript_data: dict[str, Any] | None = st.session_state.get("transcript_data")
    if transcript_data is None:
        if transcript_cache.is_file():
            try:
                transcript_data = load_transcript(transcript_cache)
                st.session_state["transcript_data"] = transcript_data
            except (FileNotFoundError, ValueError, AnalysisError) as exc:
                st.error(f"Gagal memuat transkrip untuk subtitle: {exc}")
                return
        else:
            st.error(
                "Data transkrip tidak tersedia. Jalankan tombol 'Proses & Analisis AI' terlebih dahulu."
            )
            return

    words: list[dict[str, Any]] = transcript_data.get("words", [])
    total = len(selected_items)
    progress_bar = st.progress(0.0, text="Menyiapkan render klip...")
    status_box = st.empty()

    # Pada mode YouTube, unduh semua segmen terpilih dalam 1 sesi yt-dlp (anti-bot & hemat request)
    downloaded_segments: list[Path] = []
    if is_youtube:
        assert yt_url is not None
        yt_id = str(yt_info["id"]) if yt_info else "yt"
        segment_specs = [
            (
                float(clip["start_time"]),
                float(clip["end_time"]),
                f"yt_{yt_id}_clip_{orig_idx + 1:02d}",
            )
            for orig_idx, clip in selected_items
        ]
        status_box.info(
            f"Mengunduh {total} segmen klip terpilih dari YouTube dalam 1 sesi (hemat request)..."
        )
        try:
            downloaded_segments = download_video_segments(
                yt_url,
                segment_specs,
                cookies_file=source_ctx.get("cookies_file"),
            )
        except (FileNotFoundError, ValueError, YouTubeDownloadError, OSError) as exc:
            status_box.empty()
            progress_bar.empty()
            st.error(str(exc))
            return

    succeeded = 0
    failed = 0

    try:
        for step, (orig_idx, clip) in enumerate(selected_items, start=1):
            title = str(clip["title"])
            start_t = float(clip["start_time"])
            end_t = float(clip["end_time"])
            clip_duration = max(0.1, end_t - start_t)
            segment_path: Path | None = (
                downloaded_segments[step - 1] if is_youtube else None
            )

            try:
                ass_path = build_safe_output_path(
                    TEMP_DIR,
                    title,
                    prefix=f"clip_{orig_idx + 1:02d}",
                    ext=".ass",
                    overwrite=True,
                )
                # Offset timestamp subtitle selalu dimulai dari detik 0.0 relatif terhadap start_t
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

                status_box.info(f"[{step}/{total}] Merender: **{title}**...")
                if is_youtube:
                    assert segment_path is not None
                    # File segmen sudah mulai dari detik 0.0 sehingga selaras dengan subtitle .ass
                    rendered_path = render_clip(
                        segment_path,
                        mp4_path,
                        0.0,
                        clip_duration,
                        ass_path,
                        crop_mode=crop_mode,
                        preset=settings["ffmpeg_preset"],
                        overwrite=settings["overwrite_output"],
                    )
                else:
                    assert local_video is not None
                    rendered_path = render_clip(
                        local_video,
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
            except (
                FileNotFoundError,
                ValueError,
                YouTubeDownloadError,
                MediaProcessingError,
                OSError,
            ) as exc:
                failed += 1
                st.error(f"Gagal merender klip #{orig_idx + 1} (**{title}**): {exc}")
            finally:
                if segment_path is not None:
                    segment_path.unlink(missing_ok=True)

            progress_bar.progress(step / total, text=f"Selesai memproses {step}/{total} klip.")
    finally:
        for leftover_seg in downloaded_segments:
            leftover_seg.unlink(missing_ok=True)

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
        "Ubah video lokal atau link YouTube menjadi draft klip vertikal 9:16 dengan subtitle dinamis & Auto Face-Tracking (v0.2)."
    )

    source_ctx = _render_video_selector(settings["num_clips"])

    st.divider()
    st.subheader("2. Proses & Analisis AI")
    if st.button(
        "🚀 Proses & Analisis AI",
        type="primary",
        width="stretch",
        disabled=not source_ctx["ready"],
    ):
        _run_analysis_pipeline(source_ctx, settings)

    _render_clip_selection_and_render(source_ctx, settings)
    _render_gallery()


if __name__ == "__main__":
    main()
