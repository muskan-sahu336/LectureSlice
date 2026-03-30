# 🎬 Clip Curator

AI-powered YouTube lecture segmenter — paste a URL, get topics, summaries & downloadable clips.

---

## ✅ Features
- Auto-fetches transcript from YouTube captions
- Detects topics using **Gemini 1.5 Flash** (free tier)
- Generates a **text summary** for each topic
- **Clips the video** into per-topic downloadable MP4s

---

## 🔧 Setup

### 1. Install system dependencies
```bash
# Install ffmpeg (required for video clipping)
sudo apt install ffmpeg        # Linux
brew install ffmpeg            # macOS

# Install yt-dlp (required for video download)
pip install yt-dlp
# OR
sudo apt install yt-dlp
```

### 2. Install Python packages
```bash
pip install -r requirements.txt
```

### 3. Get a free Gemini API key
- Go to: https://aistudio.google.com/app/apikey
- Create a free API key (no credit card needed)

### 4. Run the app
```bash
streamlit run app.py
```

---

## 📋 How to Use
1. Open the app in your browser (usually http://localhost:8501)
2. Paste a YouTube lecture URL
3. Enter your Gemini API key
4. Click **Analyze Lecture**
5. Wait for topics to be detected and clips to be generated
6. Download individual topic clips!

---

## ⚠️ Notes
- Video must have **captions enabled** (auto-generated captions work fine)
- Longer videos (1+ hour) take more time to download and clip
- Gemini free tier: 15 requests/minute, 1500 requests/day — more than enough

---

## 🛠 Tech Stack
| Component | Tool |
|---|---|
| Web UI | Streamlit |
| Transcript | youtube-transcript-api |
| AI Topic Detection | Google Gemini 1.5 Flash |
| Video Download | yt-dlp |
| Video Clipping | ffmpeg |
