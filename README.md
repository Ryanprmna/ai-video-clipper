# 🎬 Clipper Tools (AI Semi-Automated Video Clipper)

**Clipper Tools** adalah aplikasi web lokal (*Local Web App*) berbasis Python untuk membantu *clipper* mengubah video berdurasi panjang menjadi beberapa *draft* klip pendek vertikal (9:16) secara semi-otomatis menggunakan AI.

Project ini dibangun untuk mempercepat alur kerja *clipping* sehari-hari—memangkas waktu menonton video panjang secara manual, menemukan momen berpotensi viral dengan cepat, serta menghasilkan subtitle dinamis tanpa perlu berlangganan aplikasi editing berbayar.

---

## ✨ Fitur Utama (v0.1 - MVP)

- **Ekstraksi Audio Ringan:** Memisahkan dan mengompresi audio dari video panjang menggunakan FFmpeg agar siap diproses API tanpa membebani perangkat.
- **Transkripsi Word-Level:** Mengubah audio menjadi teks lengkap beserta *timestamp* akurat per kata menggunakan **Groq API (Whisper Large v3 Turbo)**.
- **AI Viral Finder:** Menganalisis transkrip menggunakan **Google Gemini API (Gemini 2.5 Flash)** untuk merekomendasikan 5–10 kandidat klip terbaik lengkap dengan judul/hook dan alasan potensi viralnya.
- **Auto Cut & Crop 9:16:** Memotong video berdasarkan kandidat klip yang dipilih pengguna dan mengubah rasio aspek ke vertikal (9:16).
- **Dynamic Highlight Subtitle:** Menghasilkan subtitle dinamis format `.ass` (warna teks berubah otomatis mengikuti kata yang sedang diucapkan) dengan preset style yang bisa disesuaikan, lalu di-render langsung ke video.

---

## 🛠️ Tech Stack

| Komponen | Teknologi |
| :--- | :--- |
| **Bahasa Pemrograman** | Python 3.11+ |
| **Antarmuka (UI)** | Streamlit |
| **Pemrosesan Video & Audio** | FFmpeg + Format Subtitle `.ass` |
| **Speech-to-Text (STT)** | Groq API (`whisper-large-v3-turbo`) |
| **LLM Analyzer** | Google Gemini API (`gemini-2.5-flash`) |

---

## 📁 Struktur Project

```text
clipper-tools/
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
│   └── subtitle.py       # Generator file subtitle dinamis (.ass)
└── workspace/            # Folder kerja lokal (diabaikan git)
    ├── input/            # Video panjang mentah
    ├── temp/             # Audio .mp3, transkrip .json, file .ass
    └── output/           # Hasil render draft klip 9:16
```

---

## ⚙️ Prasyarat & Instalasi

1. Pastikan **Python 3.11+** dan **FFmpeg** sudah terinstall dan terdaftar di PATH sistem.
2. Clone repository ini:
   ```bash
   git clone https://github.com/username-kamu/clipper-tools.git
   cd clipper-tools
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
5. Buat file `.env` di root folder (atau salin dari `.env.example`) dan masukkan API Key kamu:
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

## 🗺️ Roadmap Pengembangan

- [x] **v0.1 (MVP):** Ekstrak audio, transkripsi per kata, rekomendasi klip AI, potong & crop 9:16, subtitle dinamis `.ass`, UI Streamlit.
- [ ] **v0.2 (Next):** *Auto face-tracking* untuk crop 9:16, integrasi rekomendasi/sisipan B-roll otomatis, dan efek transisi dasar.

---

## 📄 Lisensi

Project ini dibuat untuk penggunaan pribadi dan pembelajaran (*project-based learning*).