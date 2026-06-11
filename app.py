import streamlit as st
import os
import subprocess
import re
import numpy as np
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
import nltk

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="LectureSlice", page_icon="🎬", layout="wide")

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f0f0f; color: #f0f0f0; }
    h1, h2, h3 { color: #ffffff; }
    .topic-card {
        background: #1a1a2e;
        border-left: 4px solid #e94560;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
    }
    .topic-title { font-size: 1.1rem; font-weight: 700; color: #e94560; }
    .topic-time { font-size: 0.85rem; color: #888; margin-bottom: 8px; }
    .summary-text { font-size: 0.95rem; color: #ccc; line-height: 1.6; }
    .stButton > button {
        background: #e94560; color: white;
        border: none; border-radius: 6px;
        padding: 8px 20px; font-weight: 600;
    }
    .stButton > button:hover { background: #c73652; }
    .stTextInput > div > div > input {
        background: #1a1a1a; color: white;
        border: 1px solid #333; border-radius: 6px;
    }
    .status-box {
        background: #111; border: 1px solid #333;
        border-radius: 6px; padding: 10px 16px;
        font-size: 0.9rem; color: #aaa; margin: 6px 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_video_id(url: str):
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11})",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def fetch_transcript(video_id: str):
    try:
        return YouTubeTranscriptApi.get_transcript(video_id)
    except Exception as e:
        st.error(f"Transcript Error: {e}")
        return None


def chunk_transcript(transcript, chunk_size=30):
    """Group transcript segments into ~30-second chunks."""
    chunks = []
    current_text = []
    current_start = transcript[0]["start"]
    current_duration = 0

    for seg in transcript:
        current_text.append(seg["text"])
        current_duration += seg["duration"]
        if current_duration >= chunk_size:
            chunks.append({
                "text": " ".join(current_text),
                "start": current_start,
                "end": seg["start"] + seg["duration"]
            })
            current_text = []
            current_start = seg["start"] + seg["duration"]
            current_duration = 0

    if current_text:
        chunks.append({
            "text": " ".join(current_text),
            "start": current_start,
            "end": transcript[-1]["start"] + transcript[-1]["duration"]
        })
    return chunks


def detect_topic_boundaries(chunks, threshold=0.25):
    """Use TF-IDF cosine similarity — big drop = topic boundary."""
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(texts)

    similarities = []
    for i in range(len(chunks) - 1):
        sim = cosine_similarity(tfidf[i], tfidf[i + 1])[0][0]
        similarities.append(sim)

    if not similarities:
        return [0]

    mean_sim = np.mean(similarities)
    std_sim = np.std(similarities)
    dynamic_threshold = max(threshold, mean_sim - 0.5 * std_sim)

    boundaries = [0]
    for i, sim in enumerate(similarities):
        if sim < dynamic_threshold:
            boundaries.append(i + 1)
    return boundaries


def merge_small_topics(chunks, boundaries, min_duration=60):
    """Merge topic segments shorter than min_duration seconds."""
    segments = []
    for i in range(len(boundaries)):
        start_idx = boundaries[i]
        end_idx = boundaries[i + 1] if i + 1 < len(boundaries) else len(chunks)
        seg_chunks = chunks[start_idx:end_idx]
        segments.append({
            "chunks": seg_chunks,
            "start": seg_chunks[0]["start"],
            "end": seg_chunks[-1]["end"],
            "duration": seg_chunks[-1]["end"] - seg_chunks[0]["start"]
        })

    merged = [segments[0]]
    for seg in segments[1:]:
        if seg["duration"] < min_duration:
            merged[-1]["chunks"].extend(seg["chunks"])
            merged[-1]["end"] = seg["end"]
            merged[-1]["duration"] = merged[-1]["end"] - merged[-1]["start"]
        else:
            merged.append(seg)
    return merged


def summarize_text(text, sentence_count=4):
    """Extractive summarization using LSA (sumy)."""
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary = summarizer(parser.document, sentence_count)
        result = " ".join(str(s) for s in summary)
        return result if result.strip() else text[:300] + "..."
    except Exception:
        return text[:300] + "..."


def name_topic(text, index):
    """Generate a topic name from top TF-IDF keywords."""
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5)
        vectorizer.fit_transform([text])
        keywords = vectorizer.get_feature_names_out()
        name = " ".join(k.capitalize() for k in keywords[:3])
        return name if name.strip() else f"Topic {index + 1}"
    except Exception:
        return f"Topic {index + 1}"


def seconds_to_mmss(s):
    m, sec = divmod(int(s), 60)
    return f"{m:02d}:{sec:02d}"


def download_video(url, out_path, status_placeholder):
    status_placeholder.markdown(
        '<div class="status-box">⬇️ Downloading video (this may take a minute)...</div>',
        unsafe_allow_html=True
    )
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "-o", out_path, url
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def clip_video(input_path, start, end, out_path):
    duration = max(1, end - start)
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(int(start)),
        "-i", input_path,
        "-t", str(int(duration)),
        "-c:v", "libx264", "-c:a", "aac",
        "-preset", "fast", out_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


# ── UI ────────────────────────────────────────────────────────────────────────

st.markdown("# 🎬 LectureSlice")
st.markdown("**Paste a YouTube lecture URL → Get auto-detected topics, summaries & clipped videos**")
st.caption("No API key needed · Fully free · Works offline")
st.markdown("---")

yt_url = st.text_input("🔗 YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
run_btn = st.button("🚀 Analyze Lecture")

if run_btn:
    if not yt_url:
        st.error("Please provide a YouTube URL.")
        st.stop()

    video_id = extract_video_id(yt_url)
    if not video_id:
        st.error("Could not extract video ID. Please check the URL.")
        st.stop()

    status = st.empty()

    # Step 1: Transcript
    status.markdown('<div class="status-box">📝 Fetching transcript...</div>', unsafe_allow_html=True)
    transcript = fetch_transcript(video_id)
    if not transcript:
        st.error("❌ No captions found for this video. Please use a video with auto-generated or manual captions.")
        st.stop()
    status.markdown('<div class="status-box">✅ Transcript fetched!</div>', unsafe_allow_html=True)

    # Step 2: Topic detection
    status.markdown('<div class="status-box">🧠 Detecting topics with NLP...</div>', unsafe_allow_html=True)
    chunks = chunk_transcript(transcript, chunk_size=30)
    boundaries = detect_topic_boundaries(chunks)
    segments = merge_small_topics(chunks, boundaries, min_duration=60)
    status.markdown(f'<div class="status-box">✅ Detected {len(segments)} topics!</div>', unsafe_allow_html=True)

    # Step 3: Download video
    os.makedirs("/tmp/lectureslice", exist_ok=True)
    video_path = f"/tmp/lectureslice/{video_id}.mp4"
    if not os.path.exists(video_path):
        ok = download_video(yt_url, video_path, status)
        if not ok:
            st.error("❌ Failed to download video. The video may be restricted or unavailable.")
            st.stop()
    status.markdown('<div class="status-box">✅ Video downloaded! Generating clips...</div>', unsafe_allow_html=True)

    # Step 4: Display results
    st.markdown("---")
    st.markdown("## 📚 Topics Detected")

    for i, seg in enumerate(segments):
        full_text = " ".join(c["text"] for c in seg["chunks"])
        topic_name = name_topic(full_text, i)
        summary = summarize_text(full_text, sentence_count=4)
        start = seg["start"]
        end = seg["end"]

        st.markdown(f"""
        <div class="topic-card">
            <div class="topic-title">📌 {i+1}. {topic_name}</div>
            <div class="topic-time">⏱ {seconds_to_mmss(start)} → {seconds_to_mmss(end)}</div>
            <div class="summary-text">{summary}</div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("📄 View transcript segment"):
            st.write(full_text)

        clip_path = f"/tmp/lectureslice/{video_id}_topic_{i+1}.mp4"
        if not os.path.exists(clip_path):
            ok = clip_video(video_path, start, end, clip_path)
        else:
            ok = True

        if ok and os.path.exists(clip_path):
            with open(clip_path, "rb") as f:
                st.download_button(
                    label=f"⬇️ Download Clip — {topic_name}",
                    data=f,
                    file_name=f"topic_{i+1}_{topic_name.replace(' ', '_')[:30]}.mp4",
                    mime="video/mp4",
                    key=f"dl_{i}"
                )
        else:
            st.warning(f"⚠️ Could not generate clip for: {topic_name}")

    status.markdown('<div class="status-box">✅ All done!</div>', unsafe_allow_html=True)
