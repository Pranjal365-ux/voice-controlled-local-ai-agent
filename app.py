"""
app.py
------
Streamlit UI for the Voice-Controlled Local AI Agent.
Provides audio file upload, text input fallback, and displays pipeline results.
"""

import logging
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

# ── Logging Setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("agent.log", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)


# ── Page Config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Voice AI Agent",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ── Helper Functions ──────────────────────────────────────────────────────────

def check_ollama_status() -> bool:
    """Check if Ollama server is reachable."""
    try:
        import requests
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def render_result(result):
    """Render the full pipeline result in the Streamlit UI."""
    if not result.success and result.error_message:
        st.markdown(
            f'<div class="error-banner">❌ {result.error_message}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="success-banner">✅ Pipeline completed in {result.total_time:.2f}s</div>',
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        # Transcription card
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-label">🎙️ Transcribed Text</div>', unsafe_allow_html=True)
        display_text = result.transcribed_text if result.transcribed_text else "— (text mode, STT skipped)"
        st.markdown(f'<div class="result-value">"{display_text}"</div>', unsafe_allow_html=True)
        if result.transcription_time > 0:
            st.markdown(f'<span class="timing-chip">⏱ {result.transcription_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Action card
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-label">⚡ Action Taken</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-value">{result.action_taken or "—"}</div>', unsafe_allow_html=True)
        if result.tool_time > 0:
            st.markdown(f'<span class="timing-chip">⏱ {result.tool_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        # Intent card
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-label">🧭 Detected Intent</div>', unsafe_allow_html=True)
        if result.intent:
            badge_class = f"intent-{result.intent}"
            st.markdown(
                f'<span class="intent-badge {badge_class}">'
                f'{result.intent.replace("_", " ").upper()}</span>',
                unsafe_allow_html=True
            )
            st.markdown("<br><br>", unsafe_allow_html=True)
            conf_pct = int(result.intent_confidence * 100)
            st.progress(result.intent_confidence, text=f"Confidence: {conf_pct}%")
            st.caption(f"📌 Task: {result.extracted_task}")
        else:
            st.markdown('<div class="result-value" style="color:#666;">—</div>', unsafe_allow_html=True)
        if result.intent_time > 0:
            st.markdown(f'<span class="timing-chip">⏱ {result.intent_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Timing card
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-label">📈 Timing Breakdown</div>', unsafe_allow_html=True)
        if result.transcription_time > 0:
            st.markdown(f'<span class="timing-chip">🎙️ STT: {result.transcription_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown(f'<span class="timing-chip">🧭 Intent: {result.intent_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown(f'<span class="timing-chip">⚙️ Tool: {result.tool_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown(f'<span class="timing-chip">🏁 Total: {result.total_time:.2f}s</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Tool output section
    if result.tool_output:
        st.markdown("---")
        st.markdown("## 📤 Output")
        intent = result.intent

        if intent == "write_code":
            lang = result.tool_output.get("language", "python").lower()
            code = result.tool_output.get("code", "")
            filepath = result.tool_output.get("filepath", "")
            st.markdown(
                f"**Language:** `{result.tool_output.get('language', 'Unknown')}` | "
                f"**Saved to:** `{filepath}`"
            )
            st.code(code, language=lang)

        elif intent == "create_file":
            content = result.tool_output.get("content", "")
            filepath = result.tool_output.get("filepath", "")
            st.markdown(f"**Saved to:** `{filepath}`")
            st.text_area("File Content", value=content, height=200, disabled=True)

        elif intent == "summarize":
            summary = result.tool_output.get("summary", "")
            key_points = result.tool_output.get("key_points", [])
            col_s, col_k = st.columns([1, 1])
            with col_s:
                st.markdown("**📝 Summary**")
                st.info(summary)
            with col_k:
                st.markdown("**🔑 Key Points**")
                for point in key_points:
                    st.markdown(f"• {point}")

        elif intent == "chat":
            response = result.tool_output.get("response", "")
            st.markdown("**💬 Response**")
            st.markdown(
                f'<div class="result-card"><div class="result-value" style="line-height:1.8;">'
                f'{response}</div></div>',
                unsafe_allow_html=True
            )

        with st.expander("🔍 Raw Pipeline Output (JSON)"):
            st.json(result.to_dict())


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Global Typography */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }

    /* Overall App Background & Theming */
    .stApp > header {
        background-color: transparent !important;
        background-image: none !important;
    }
    
    .stApp {
        background: radial-gradient(circle at 15% 50%, rgba(20, 16, 40, 1), rgba(10, 8, 20, 1) 60%) !important;
        color: #e2e8f0;
    }

    /* Main Typography */
    .main-title {
        font-size: 3.5rem; 
        font-weight: 700;
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%, #4facfe);
        background-size: 200% auto;
        -webkit-background-clip: text; 
        -webkit-text-fill-color: transparent;
        animation: shine 3s linear infinite;
        margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }
    
    @keyframes shine {
        to { background-position: 200% center; }
    }

    .subtitle {
        color: #94a3b8; font-size: 1.1rem; margin-top: 0;
        font-weight: 300; letter-spacing: 0.05em;
    }

    /* Glassmorphic Cards */
    .result-card, .sidebar-section {
        background: rgba(30, 31, 46, 0.45);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px; 
        padding: 1.5rem; 
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: transform 0.3s cubic-bezier(0.25, 0.8, 0.25, 1), box-shadow 0.3s ease, border-color 0.3s ease;
    }
    
    .result-card:hover, .sidebar-section:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 30px rgba(0, 198, 255, 0.15);
        border-color: rgba(255, 255, 255, 0.2);
    }

    /* Labels and Values */
    .result-label {
        font-size: 0.8rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.2em; color: #00f2fe; margin-bottom: 0.8rem;
    }
    .result-value { font-size: 1.05rem; color: #f8fafc; line-height: 1.7; font-weight: 400;}

    /* Badges */
    .intent-badge {
        display: inline-flex; align-items: center; justify-content: center;
        padding: 0.4rem 1.2rem; border-radius: 30px; 
        font-weight: 700; font-size: 0.85rem; letter-spacing: 0.1em; 
        text-transform: uppercase;
        box-shadow: 0 0 15px rgba(0,0,0,0.3);
    }
    .intent-chat         { background: rgba(30, 58, 95, 0.6); color: #4facfe; border: 1px solid rgba(79, 172, 254, 0.3); }
    .intent-create_file  { background: rgba(26, 51, 32, 0.6); color: #00e676; border: 1px solid rgba(0, 230, 118, 0.3); }
    .intent-write_code   { background: rgba(45, 31, 61, 0.6); color: #d53fff; border: 1px solid rgba(213, 63, 255, 0.3); }
    .intent-summarize    { background: rgba(61, 43, 0, 0.6); color: #ffab00; border: 1px solid rgba(255, 171, 0, 0.3); }

    /* Success & Error Banners */
    .success-banner, .error-banner {
        border-radius: 12px; padding: 1rem 1.5rem;
        font-weight: 500; font-size: 1.05rem;
        display: flex; align-items: center; gap: 0.5rem;
        backdrop-filter: blur(10px);
    }
    .success-banner {
        background: linear-gradient(90deg, rgba(13, 51, 32, 0.7), rgba(0,0,0,0));
        border-left: 4px solid #00e676; color: #00e676;
    }
    .error-banner {
        background: linear-gradient(90deg, rgba(61, 13, 13, 0.7), rgba(0,0,0,0));
        border-left: 4px solid #ff1744; color: #ff8a80;
    }

    /* Timing Chips */
    .timing-chip {
        display: inline-flex; align-items: center; justify-content: center;
        background: rgba(0, 0, 0, 0.3); border: 1px solid #334155;
        border-radius: 30px; padding: 0.3rem 0.8rem;
        font-size: 0.8rem; color: #cbd5e1;
        font-family: 'JetBrains Mono', monospace; margin: 0.3rem 0.3rem 0.3rem 0;
        transition: all 0.2s ease;
    }
    .timing-chip:hover {
        background: rgba(255, 255, 255, 0.1); color: #fff; border-color: #4facfe;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white; border: none; border-radius: 50px;
        font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase;
        padding: 0.75rem 2.5rem; box-shadow: 0 4px 15px rgba(0, 242, 254, 0.3);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.02);
        box-shadow: 0 8px 25px rgba(0, 242, 254, 0.5);
        color: white;
        border: none;
    }
    .stButton > button:active {
        transform: scale(0.98);
    }

    /* Inputs areas: Textarea, uploader */
    div[data-testid="stFileUploader"] {
        background: rgba(30, 31, 46, 0.3);
        border: 2px dashed rgba(79, 172, 254, 0.5); 
        border-radius: 16px; padding: 2rem;
        transition: all 0.3s ease;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #00f2fe;
        background: rgba(79, 172, 254, 0.05);
    }
    
    .stTextArea > div > div > textarea {
        background: rgba(30, 31, 46, 0.45) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px; color: #fff;
        padding: 1rem;
        font-family: inherit;
    }
    .stTextArea > div > div > textarea:focus {
        border-color: #00f2fe !important;
        box-shadow: 0 0 0 2px rgba(0, 242, 254, 0.2) !important;
    }
    
    /* Code Blocks */
    .stCodeBlock {
        border-radius: 12px !important;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Pulse animation for record button */
    @keyframes pulse-ring {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(255, 23, 68, 0.5); }
        70% { transform: scale(1); box-shadow: 0 0 0 12px rgba(255, 23, 68, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(255, 23, 68, 0); }
    }
    .recording-active { animation: pulse-ring 1.5s ease-in-out infinite; }
    .record-hint {
        text-align: center; color: #94a3b8; font-size: 0.95rem;
        margin-top: 1rem; letter-spacing: 0.02em;
    }
    .record-hint span { color: #00f2fe; font-weight: 600; }

    /* Streamlit Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem; background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 60px; white-space: pre-wrap;
        background-color: transparent;
        border-radius: 0; color: #94a3b8; font-weight: 500;
        font-size: 1.05rem; letter-spacing: 0.02em;
    }
    .stTabs [aria-selected="true"] { 
        color: #00f2fe !important; 
        border-bottom-color: #00f2fe !important; 
    }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown('<h1 class="main-title">🎙️ Voice AI Agent</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Local • Private • Voice-Controlled Intelligence</p>',
        unsafe_allow_html=True
    )
with col_status:
    st.markdown("<br>", unsafe_allow_html=True)
    if check_ollama_status():
        st.success("🟢 Ollama Online")
    else:
        st.error("🔴 Ollama Offline")

st.markdown("---")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("**🧠 Whisper Model Size**")
    whisper_model = st.select_slider(
        "Model",
        options=["tiny", "base", "small", "medium"],
        value="base",
        label_visibility="collapsed"
    )
    model_info = {
        "tiny":   "🚀 Fastest | Lower accuracy",
        "base":   "⚡ Fast | Good accuracy ✓ Recommended",
        "small":  "🎯 Balanced | Better accuracy",
        "medium": "🏆 Best accuracy | Slowest"
    }
    st.caption(model_info[whisper_model])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("**📁 Output Files**")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    files = sorted(output_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True) \
            if output_dir.exists() else []
    st.caption(f"{len(files)} file(s) in output/")
    for f in files[:6]:
        st.markdown(f"`{f.name}` — {f.stat().st_size / 1024:.1f} KB")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("**🔗 Stack**")
    st.markdown("""
- **STT**: faster-whisper (CPU)
- **Decode**: FFmpeg
- **LLM**: Ollama / phi3
- **UI**: Streamlit
- **Files**: Sandboxed → `output/`
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.checkbox("📋 Show Recent Logs"):
        if Path("agent.log").exists():
            with open("agent.log") as f:
                lines = f.readlines()[-25:]
            st.code("".join(lines), language=None)
        else:
            st.caption("No log file yet.")


# ── Input Area ────────────────────────────────────────────────────────────────
tab_record, tab_upload, tab_text = st.tabs(["🎙️ Record Voice", "🎵 Upload Audio File", "⌨️ Text Input"])

audio_path_to_process = None
text_to_process = None
process_triggered = False

# ── Tab 1: Live Recording (PRIMARY) ───────────────────────────────────────────
with tab_record:
    st.markdown(
        '<p class="record-hint">Click the microphone below to <span>start recording</span> directly in your browser.</p>',
        unsafe_allow_html=True
    )
    recorded_audio = st.audio_input(
        "Hold to record, release to stop",
        label_visibility="collapsed",
        key="live_recording"
    )

    if recorded_audio is not None:
        st.audio(recorded_audio)
        st.markdown('<p class="record-hint">✅ Recording captured — ready to run!</p>', unsafe_allow_html=True)
        if st.button("🚀 Run Agent", use_container_width=True, key="btn_record"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(recorded_audio.getvalue())
                audio_path_to_process = tmp.name
            process_triggered = True

# ── Tab 2: File Upload ────────────────────────────────────────────────────────
with tab_upload:
    st.markdown("##### Upload an Audio File")
    st.caption("Supported formats: .wav · .mp3 · .m4a · .ogg · .flac")

    uploaded_file = st.file_uploader(
        "Drop audio file here",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)
        st.caption(f"📎 **{uploaded_file.name}** — {uploaded_file.size / 1024:.1f} KB")
        if st.button("🚀 Run Agent", use_container_width=True, key="btn_audio"):
            suffix = Path(uploaded_file.name).suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded_file.getvalue())
                audio_path_to_process = tmp.name
            process_triggered = True

# ── Tab 3: Text Input ─────────────────────────────────────────────────────────
with tab_text:
    st.markdown("##### Direct Text Input")
    st.caption("Skip speech-to-text and test intent detection + tools directly.")

    text_val = st.text_area(
        "Command",
        placeholder='e.g. "Write a Python bubble sort" · "Create a file called tasks.txt" · "What is machine learning?"',
        height=140,
        label_visibility="collapsed"
    )
    if st.button("🚀 Run Agent", key="btn_text", use_container_width=True):
        if text_val.strip():
            text_to_process = text_val.strip()
            process_triggered = True
        else:
            st.warning("⚠️ Please enter some text first.")


# ── Pipeline Execution ────────────────────────────────────────────────────────
if process_triggered:
    from agent.pipeline import run_pipeline, run_text_pipeline

    st.markdown("---")
    st.markdown("## 📊 Pipeline Results")

    with st.spinner("🤖 Agent is working..."):
        try:
            if audio_path_to_process:
                result = run_pipeline(audio_path_to_process, whisper_model=whisper_model)
                try:
                    os.unlink(audio_path_to_process)
                except OSError:
                    pass
            else:
                result = run_text_pipeline(text_to_process)

        except Exception as e:
            logger.error(f"Critical pipeline error: {e}", exc_info=True)
            st.error(f"❌ A critical error occurred: {e}")
            st.stop()

    render_result(result)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#555; font-size:0.82rem;">'
    '🔒 All processing is 100% local — no API keys, no data leaves your machine<br>'
    'faster-whisper · FFmpeg · Ollama (mistral) · Streamlit'
    '</p>',
    unsafe_allow_html=True
)
