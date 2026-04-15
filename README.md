# 🎙️ Voice-Controlled Local AI Agent

A fully local, privacy-first voice agent that accepts audio input, transcribes speech, detects intent using a local LLM, and executes actions — all without sending any data to the cloud.

---

## 📦 Project Structure

```text
voice_agent/
├── app.py                  # Streamlit web UI (entry point)
├── requirements.txt        # Python dependencies
├── agent/
│   ├── __init__.py
│   ├── stt.py              # Speech-to-Text (faster-whisper + FFmpeg)
│   ├── intent.py           # Intent detection (Ollama / phi3)
│   ├── tools.py            # Tool execution (file, code, summarize, chat)
│   └── pipeline.py         # Orchestration pipeline
├── output/                 # All generated files are saved here (auto-created)
└── agent.log               # Runtime log file (auto-created)
```

---

## ✨ Features

- **🎙️ Audio Input**: Upload or record audio directly in the browser.
- **📝 Local Transcription**: Powered by `faster-whisper` for high-performance CPU inference.
- **🔊 Universal Audio Support**: Uses `FFmpeg` to handle `.wav`, `.mp3`, `.m4a`, `.ogg`, and `.flac`.
- **🧠 Local Intent Detection**: Leverages `Ollama` with the `phi3` model for privacy and offline capability.
- **🗂️ Managed Toolset**: Supports `create_file`, `write_code`, `summarize`, and `chat`.
- **🛡️ Sandboxed Environment**: All file operations are restricted to the `output/` directory.

---

## 🚀 Setup & Installation

### 1. Prerequisites

#### Install FFmpeg
The backend requires FFmpeg for audio re-sampling and format conversion.
- **Windows**: Download from [ffmpeg.org](https://ffmpeg.org/download.html), extract, and add the `bin` folder to your System `PATH`.
- **macOS**: `brew install ffmpeg`
- **Linux**: `sudo apt update && sudo apt install ffmpeg -y`

#### Install Ollama
1. Download and install Ollama from [ollama.com](https://ollama.com).
2. Pull the required model:
   ```bash
   ollama pull phi3
   ```
3. Start the Ollama server:
   ```bash
   ollama serve
   ```

### 2. Python Environment

```bash
# Create a virtual environment
python -m venv venv

# Activate the environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Application

Ensure the Ollama server is running in a separate terminal, then launch the UI:
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 🏗️ Architecture Explanation

The system follows a modular pipeline architecture designed for local-first execution:

1.  **Ingestion Layer (Streamlit)**: Captures audio via browser-based recording or file upload.
2.  **STT Layer (faster-whisper)**: 
    - **Step 2a**: Raw audio is passed to **FFmpeg** to be normalized to 16kHz mono WAV.
    - **Step 2b**: The `faster-whisper` model loads into system RAM and performs transcription.
3.  **Intelligence Layer (Ollama + phi3)**:
    - The transcribed text is sent to a local LLM with a specialized system prompt.
    - The LLM classifies the request into one of four **Intents** and extracts specific task parameters (e.g., filename, code language).
4.  **Execution Layer (Tool Dispatcher)**:
    - Maps the detected intent to a specific tool in `agent/tools.py`.
    - Tools execute logic (file I/O, summarization, etc.) in a sandboxed `output/` folder.
5.  **Output Layer**: Results are streamed back to the UI, including timing breakdowns for each stage.

---

## 🛠️ Hardware Workarounds & Optimizations

Building a high-performance AI agent on standard consumer hardware (without dedicated GPUs) required several specific workarounds:

| Challenge | Workaround Used | Implementation Details |
| :--- | :--- | :--- |
| **GPU Dependency** | `faster-whisper` CPU Inference | We use `compute_type="int8"` which quantizes weights to 8-bit, allowing Whisper to run efficiently on standard CPUs without requiring a CUDA-enabled GPU. |
| **Audio Incompatibility** | FFmpeg Normalization | STT models are highly sensitive to sample rates. We use FFmpeg as a middleware to force all inputs to **16kHz, mono, PCM WAV** before they hit the model, preventing transcription failure on compressed formats. |
| **Model Cold-Starts** | Ollama Pre-warming | LLMs often "go to sleep" to save RAM. We implemented a `keep_alive: "10m"` parameter in API calls and a non-blocking "warm-up" request during the STT phase to ensure the LLM is hot and ready by the time transcription ends. |
| **I/O Bottlenecks** | Lazy Model Loading | Models are instantiated only when first called and kept in memory, reducing the latency for subsequent voice commands. |

---

## 📁 Output & Logs

- **Generated Files**: Found in the `output/` directory. Safe filenames are generated with timestamps to prevent overwrites.
- **Logs**: A full trace of the agent's logic is written to `agent.log`.

---

## 📄 License

MIT License — Built as an internship project demonstrating local AI agent architecture.

- Run `pip install -r requirements.txt` inside the virtual environment

---

## 📄 License

MIT License — free to use, modify, and distribute for educational and commercial purposes.

---

*Built as an internship project demonstrating local AI agent architecture with voice input.*
