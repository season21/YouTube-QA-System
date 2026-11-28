"""
YouTube Q&A System - Main Streamlit Application
Hybrid Retrieval (RAG) with FAISS + BM25
"""
# import inspect
# from youtube_transcript_api import YouTubeTranscriptApi
# import streamlit as st

# st.write("FILE:", inspect.getfile(YouTubeTranscriptApi))


# import sys
# from youtube_transcript_api import YouTubeTranscriptApi
# import streamlit as st

# st.write("PYTHON:", sys.executable)
# st.write("METHODS:", dir(YouTubeTranscriptApi))




import streamlit as st
import logging
import time
from backend.pipeline import QAPipeline
from backend.utils import extract_video_id, format_timestamp, validate_youtube_url

# ─── Logging Setup ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Q&A · RAG System",
    page_icon="▶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --red: #FF2D20;
    --dark: #0A0A0A;
    --card: #141414;
    --border: #2A2A2A;
    --text: #E8E8E8;
    --muted: #666;
    --accent: #FF2D20;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--dark);
    color: var(--text);
}

.stApp { background-color: var(--dark); }

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Header */
.app-header {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 24px 0 32px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 32px;
}

.app-title {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.5px;
    margin: 0;
}

.app-title span { color: var(--red); }

.app-subtitle {
    font-size: 13px;
    color: var(--muted);
    font-family: 'Space Mono', monospace;
    margin: 0;
}

/* Cards */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
}

.card-title {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 16px;
}

/* Answer box */
.answer-box {
    background: linear-gradient(135deg, #141414 0%, #1A1A1A 100%);
    border: 1px solid var(--red);
    border-radius: 12px;
    padding: 24px;
    margin: 16px 0;
    position: relative;
}

.answer-box::before {
    content: 'ANSWER';
    position: absolute;
    top: -10px;
    left: 20px;
    background: var(--red);
    color: white;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    padding: 2px 10px;
    border-radius: 4px;
}

.answer-text {
    font-size: 16px;
    line-height: 1.7;
    color: var(--text);
}

/* Timestamp chips */
.ts-container {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}

.ts-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #1E1E1E;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 6px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    color: var(--red);
    text-decoration: none;
    transition: all 0.2s;
}

.ts-chip:hover {
    background: var(--red);
    color: white;
    border-color: var(--red);
    text-decoration: none;
}

/* Status badges */
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
}

.badge-success { background: #0D2818; color: #4CAF50; border: 1px solid #1E5C30; }
.badge-error   { background: #2D0D0D; color: #F44336; border: 1px solid #5C1E1E; }
.badge-info    { background: #0D1E2D; color: #2196F3; border: 1px solid #1E3D5C; }

/* Context chunks */
.chunk-box {
    background: #111;
    border-left: 3px solid var(--border);
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 13px;
    color: #999;
    line-height: 1.6;
}

.chunk-score {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 6px;
}

/* Streamlit overrides */
.stTextInput > div > div > input {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--red) !important;
    box-shadow: 0 0 0 2px rgba(255, 45, 32, 0.15) !important;
}

.stButton > button {
    background: var(--red) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    background: #E02010 !important;
    transform: translateY(-1px) !important;
}

.stSlider > div { color: var(--text) !important; }

div[data-testid="metric-container"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0D0D0D !important;
    border-right: 1px solid var(--border);
}

.sidebar-section {
    margin-bottom: 24px;
    padding-bottom: 24px;
    border-bottom: 1px solid var(--border);
}

.sidebar-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

/* Progress */
.stProgress > div > div { background: var(--red) !important; }

/* Expander */
.streamlit-expanderHeader {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 12px !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div>
        <p class="app-title">▶ YouTube <span>Q&A</span> System</p>
        <p class="app-subtitle">Hybrid RAG · FAISS + BM25 · flan-t5</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Session State Init ───────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "processed" not in st.session_state:
    st.session_state.processed = False
if "transcript_info" not in st.session_state:
    st.session_state.transcript_info = {}
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-label">⚙ Retrieval Settings</p>', unsafe_allow_html=True)

    alpha = st.slider(
        "Hybrid Weight (α)",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="α=1.0 → pure FAISS semantic | α=0.0 → pure BM25 keyword"
    )

    top_k = st.slider(
        "Top-K Results",
        min_value=1, max_value=10, value=3, step=1,
        help="Number of context chunks to retrieve"
    )

    st.markdown('<p class="sidebar-label" style="margin-top:16px">🔍 Debug</p>', unsafe_allow_html=True)
    show_chunks = st.checkbox("Show retrieved chunks", value=False)
    show_scores = st.checkbox("Show relevance scores", value=False)

    st.markdown('<p class="sidebar-label" style="margin-top:16px">📊 Session</p>', unsafe_allow_html=True)
    if st.session_state.processed:
        info = st.session_state.transcript_info
        st.markdown(f'<span class="badge badge-success">✓ VIDEO LOADED</span>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="margin-top:12px; font-size:13px; color:#888; line-height:2">
            Chunks: <b style="color:#eee">{info.get('num_chunks', '—')}</b><br>
            Duration: <b style="color:#eee">{info.get('duration', '—')}</b><br>
            Queries: <b style="color:#eee">{len(st.session_state.qa_history)}</b>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-info">NO VIDEO LOADED</span>', unsafe_allow_html=True)

    if st.button("🗑 Clear Session"):
        for key in ["pipeline", "video_id", "processed", "transcript_info", "qa_history"]:
            st.session_state[key] = None if key not in ["processed"] else False
            if key == "qa_history":
                st.session_state[key] = []
        st.rerun()

# ─── Main Layout ─────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 2], gap="large")

# ─── LEFT: Video Processing ───────────────────────────────────────────────────
with col1:
    st.markdown('<div class="card-title">01 · LOAD VIDEO</div>', unsafe_allow_html=True)

    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed"
    )

    process_btn = st.button("▶ Process Video", use_container_width=True)

    if process_btn:
        if not url_input.strip():
            st.markdown('<span class="badge badge-error">⚠ Please enter a YouTube URL</span>', unsafe_allow_html=True)
        elif not validate_youtube_url(url_input):
            st.markdown('<span class="badge badge-error">⚠ Invalid YouTube URL format</span>', unsafe_allow_html=True)
        else:
            video_id = extract_video_id(url_input)
            logger.info(f"Processing video: {video_id}")

            with st.spinner(""):
                progress = st.progress(0)
                status = st.empty()

                try:
                    status.markdown('<span class="badge badge-info">Fetching transcript…</span>', unsafe_allow_html=True)
                    progress.progress(20)

                    pipeline = QAPipeline()

                    status.markdown('<span class="badge badge-info">Chunking text…</span>', unsafe_allow_html=True)
                    progress.progress(40)

                    info = pipeline.load_video(url_input)
                    progress.progress(60)

                    status.markdown('<span class="badge badge-info">Building FAISS index…</span>', unsafe_allow_html=True)
                    progress.progress(80)

                    time.sleep(0.3)  # let UI update
                    progress.progress(100)
                    status.empty()

                    st.session_state.pipeline = pipeline
                    st.session_state.video_id = video_id
                    st.session_state.processed = True
                    st.session_state.transcript_info = info
                    st.session_state.qa_history = []

                    logger.info(f"Video processed: {info}")
                    st.markdown(f'<span class="badge badge-success">✓ Ready — {info["num_chunks"]} chunks indexed</span>', unsafe_allow_html=True)

                except Exception as e:
                    logger.error(f"Pipeline error: {e}")
                    progress.empty()
                    status.empty()
                    st.markdown(f'<span class="badge badge-error">⚠ {str(e)}</span>', unsafe_allow_html=True)

    # ─── Video Preview ────────────────────────────────────────────────────────
    if st.session_state.processed and st.session_state.video_id:
        st.markdown("---")
        st.markdown('<div class="card-title">02 · VIDEO PREVIEW</div>', unsafe_allow_html=True)
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

# ─── RIGHT: Q&A Interface ────────────────────────────────────────────────────
with col2:
    st.markdown('<div class="card-title">03 · ASK A QUESTION</div>', unsafe_allow_html=True)

    query_input = st.text_input(
        "Your question",
        placeholder="What is this video about?",
        label_visibility="collapsed",
        disabled=not st.session_state.processed
    )

    ask_btn = st.button(
        "◎ Get Answer",
        use_container_width=True,
        disabled=not st.session_state.processed
    )

    if ask_btn:
        if not query_input.strip():
            st.markdown('<span class="badge badge-error">⚠ Please enter a question</span>', unsafe_allow_html=True)
        elif not st.session_state.pipeline:
            st.markdown('<span class="badge badge-error">⚠ Process a video first</span>', unsafe_allow_html=True)
        else:
            logger.info(f"Query: {query_input}")
            with st.spinner("Thinking…"):
                try:
                    result = st.session_state.pipeline.answer(
                        query=query_input,
                        alpha=alpha,
                        top_k=top_k
                    )

                    st.session_state.qa_history.append({
                        "query": query_input,
                        "result": result
                    })

                    logger.info(f"Answer generated. Chunks used: {len(result['chunks'])}")

                except Exception as e:
                    logger.error(f"Answer error: {e}")
                    st.markdown(f'<span class="badge badge-error">⚠ {str(e)}</span>', unsafe_allow_html=True)
                    result = None

            if result:
                # Answer
                st.markdown(f"""
                <div class="answer-box">
                    <div class="answer-text">{result['answer']}</div>
                </div>
                """, unsafe_allow_html=True)

                # Timestamps
                if result["timestamps"]:
                    st.markdown('<div class="card-title" style="margin-top:20px">🕐 RELEVANT TIMESTAMPS</div>', unsafe_allow_html=True)
                    chips = ""
                    for ts in result["timestamps"]:
                        link = f"https://www.youtube.com/watch?v={st.session_state.video_id}&t={ts['seconds']}"
                        chips += f'<a href="{link}" target="_blank" class="ts-chip">▶ {ts["label"]}</a>'
                    st.markdown(f'<div class="ts-container">{chips}</div>', unsafe_allow_html=True)

                # Debug: retrieved chunks
                if show_chunks:
                    with st.expander("📄 Retrieved Chunks", expanded=False):
                        for i, chunk in enumerate(result["chunks"]):
                            score_html = f'<div class="chunk-score">CHUNK {i+1} · SCORE: {chunk["score"]:.4f}</div>' if show_scores else f'<div class="chunk-score">CHUNK {i+1}</div>'
                            st.markdown(f"""
                            {score_html}
                            <div class="chunk-box">{chunk['text'][:300]}{'…' if len(chunk['text']) > 300 else ''}</div>
                            """, unsafe_allow_html=True)

    # ─── Q&A History ─────────────────────────────────────────────────────────
    if st.session_state.qa_history:
        st.markdown("---")
        st.markdown('<div class="card-title">04 · QUERY HISTORY</div>', unsafe_allow_html=True)
        for i, item in enumerate(reversed(st.session_state.qa_history[-5:])):
            with st.expander(f"Q: {item['query'][:60]}{'…' if len(item['query']) > 60 else ''}", expanded=(i == 0)):
                st.markdown(f"**A:** {item['result']['answer']}")
                if item["result"]["timestamps"]:
                    chips = " ".join([
                        f'[▶ {ts["label"]}](https://www.youtube.com/watch?v={st.session_state.video_id}&t={ts["seconds"]})'
                        for ts in item["result"]["timestamps"]
                    ])
                    st.markdown(chips)