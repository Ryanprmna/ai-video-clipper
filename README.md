# 🎬 AI Video Clipper (Semi-Automated Local Clipper)

Aplikasi web lokal (*Local Web App*) berbasis Python untuk membantu *clipper* mengubah video berdurasi panjang (file lokal maupun link YouTube) menjadi beberapa draft klip pendek vertikal (9:16) secara semi-otomatis menggunakan AI.

Project ini dibangun untuk mempercepat alur kerja *clipping*—menghilangkan proses menonton video panjang secara manual, mencari momen menarik, dan membuat subtitle dinamis tanpa biaya langganan aplikasi berbayar, serta dioptimalkan agar tetap ringan berjalan di CPU standar tanpa GPU diskrit.

---

## ✨ Fitur Utama

### v0.1 (Core Pipeline)
- **Ekstraksi Audio Ringan:** Memisahkan dan mengompresi audio dari video panjang menggunakan FFmpeg agar siap diproses API (< 25MB).
- **Transkripsi Word-Level:** Mengubah audio menjadi teks lengkap beserta *timestamp* akurat per kata menggunakan **Groq API (Whisper Large v3 Turbo)**.
- **AI Viral Finder:** Menganalisis transkrip menggunakan **Gemini API (Gemini 2.5 Flash)** untuk merekomendasikan 5–10 kandidat klip terbaik lengkap dengan judul/hook dan alasan potensi viralnya.
- **Dynamic Highlight Subtitle:** Menghasilkan subtitle dinamis format `.ass` (warna teks berubah otomatis mengikuti kata yang sedang diucapkan) dengan preset style yang bisa disesuaikan, lalu di-*burn-in* langsung ke video.

### v0.2 (Smart Input & Visual Upgrade)
- **YouTube Smart Input (`yt-dlp`):** Cukup tempel link YouTube tanpa perlu mengunduh video penuh. Sistem hanya mengunduh stream audio saat tahap analisis AI, lalu hanya mengunduh potongan segmen klip yang dipilih saat render.
- **Auto Face-Tracking (Podcast & Solo):** Mode crop 9:16 otomatis menggunakan **OpenCV & MediaPipe FaceMesh** yang mendukung video *solo talking-head* maupun podcast 2–4 orang—dilengkapi deteksi *active speaker* (pergerakan mulut), deteksi *scene cut* (*snap* instan saat kamera berpindah), dan *smoothing* anti-goyang.

---

## 🗺️ Roadmap Pengembangan

- [x] **v0.1 (MVP):** Ekstrak audio, transkripsi per kata, rekomendasi klip AI, potong & *center-crop* 9:16, subtitle dinamis `.ass`, UI Streamlit.
- [x] **v0.2 (Smart Input & Tracking):** *Auto face-tracking* (*active speaker* + *scene cut*) dan input langsung via link YouTube (*smart segment download*).
- [ ] **v0.3 (Next):** Efek *dynamic punch-in zoom*, transisi dasar, dan rekomendasi/sisipan B-roll semi-otomatis.

---

## 🛠️ Tech Stack

| Komponen | Teknologi |
| :--- | :--- |
| **Bahasa Pemrograman** | Python 3.11+ |
| **Antarmuka (UI)** | Streamlit |
| **Pemrosesan Video & Audio** | FFmpeg + Format Subtitle `.ass` |
| **Face Tracking** | OpenCV (`opencv-python`) & MediaPipe (`FaceMesh`) |
| **YouTube Downloader** | `yt-dlp` |
| **Speech-to-Text (STT)** | Groq API (`whisper-large-v3-turbo`) |
| **LLM Analyzer** | Google Gemini API (`gemini-2.5-flash`) |

---

## 📁 Struktur Project

```text
ai-video-clipper/
├── .env                  # API keys asli (diabaikan git)
├── .env.example          # Template API keys
├── .gitignore            # Daftar file yang diabaikan git
├── README.md             # Dokumentasi utama project
├── requirements.txt      # Daftar library Python
├── app.py                # Entry point antarmuka Streamlit
├── config.py             # Pengaturan path workspace & preset style subtitle
├── services/
│   ├── __init__.py       # Package initializer
│   ├── media.py          # FFmpeg: ekstrak audio, potong, crop 9:16, burn subtitle
│   ├── transcriber.py    # Groq API: audio -> JSON timestamp per kata
│   ├── analyzer.py       # Gemini API: transkrip -> 5-10 kandidat klip viral
│   ├── subtitle.py       # Generator file subtitle dinamis (.ass)
│   ├── tracker.py        # OpenCV & MediaPipe: auto face-tracking (active speaker)
│   └── youtube.py        # yt-dlp: audio-only download & segment download
└── workspace/            # Folder kerja lokal (diabaikan git)
    ├── input/            # Video panjang mentah
    ├── temp/             # Audio .mp3, transkrip .json, file .ass, segmen YT
    └── output/           # Hasil render draft klip 9:16
```

---

## ⚙️ Prasyarat & Instalasi

1. Pastikan **Python 3.11+** dan **FFmpeg** sudah terinstall dan terdaftar di PATH sistem.
2. Clone repository ini:
   ```bash
   git clone https://github.com/Ryanprmna/ai-video-clipper.git
   cd ai-video-clipper
   ```
3. Buat dan aktifkan *virtual environment*:
   ```bash
   python -m venv venv

   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1

   # Linux / macOS:
   source venv/bin/activate
   ```
4. Install seluruh *dependencies*:
   ```bash
   pip install -r requirements.txt
   ```
5. Buat file `.env` di root folder (lihat `.env.example`) dan masukkan API Key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GROQ_API_KEY=your_groq_api_key_here
   ```

---

## 🚀 Cara Menjalankan

Jalankan perintah berikut di terminal (pastikan `venv` sudah aktif):

```bash
streamlit run app.py
```

Aplikasi akan terbuka secara otomatis di browser pada alamat `http://localhost:8501`.

---

## 📄 Lisensi

Project ini dibuat untuk penggunaan pribadi dan pembelajaran (*project-based learning*).