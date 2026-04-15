"""
agent/stt.py
------------
Speech-to-Text module using faster-whisper.
Handles audio decoding via FFmpeg before transcription.
"""

import os
import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def decode_audio_to_wav(input_path: str) -> str:
    """
    Use FFmpeg to convert any audio format to a temporary 16kHz mono WAV file.
    faster-whisper works best with 16kHz mono WAV.

    Args:
        input_path: Path to the input audio file.

    Returns:
        Path to the temporary WAV file.

    Raises:
        RuntimeError: If FFmpeg conversion fails.
        FileNotFoundError: If the input file does not exist.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    # Create a temp file that won't be auto-deleted (we manage lifecycle)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    output_path = tmp.name

    cmd = [
        "ffmpeg",
        "-y",                  # overwrite output
        "-i", input_path,      # input file
        "-ar", "16000",        # sample rate 16kHz
        "-ac", "1",            # mono channel
        "-f", "wav",           # output format
        output_path
    ]

    logger.info(f"Running FFmpeg: {' '.join(cmd)}")

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    if result.returncode != 0:
        stderr_msg = result.stderr.decode("utf-8", errors="replace")
        os.unlink(output_path)
        raise RuntimeError(f"FFmpeg failed:\n{stderr_msg}")

    logger.info(f"FFmpeg conversion successful -> {output_path}")
    return output_path


def transcribe(audio_path: str, model_size: str = "base") -> str:
    """
    Transcribe an audio file to text using faster-whisper.

    Args:
        audio_path: Path to the audio file (.wav, .mp3, .m4a, etc.)
        model_size: Whisper model size. One of: tiny, base, small, medium, large-v2.
                    Use 'base' for a good speed/accuracy balance on CPU.

    Returns:
        Transcribed text string (stripped and cleaned).

    Raises:
        RuntimeError: If transcription fails.
        FileNotFoundError: If audio file not found.
    """
    from faster_whisper import WhisperModel

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    wav_path = None
    try:
        # Decode to WAV first (handles mp3, m4a, etc.)
        suffix = Path(audio_path).suffix.lower()
        if suffix != ".wav":
            logger.info(f"Non-WAV format detected ({suffix}). Converting via FFmpeg...")
            wav_path = decode_audio_to_wav(audio_path)
            transcribe_path = wav_path
        else:
            # Even for WAV, re-encode to ensure correct sample rate
            wav_path = decode_audio_to_wav(audio_path)
            transcribe_path = wav_path

        logger.info(f"Loading faster-whisper model: {model_size}")
        # Use CPU with int8 quantization for local inference without GPU
        model = WhisperModel(model_size, device="cpu", compute_type="int8")

        logger.info("Starting transcription...")
        segments, info = model.transcribe(
            transcribe_path,
            beam_size=5,
            language=None,  # auto-detect language
            vad_filter=True  # voice activity detection to skip silence
        )

        # Collect all segment texts
        text_parts = [segment.text.strip() for segment in segments]
        full_text = " ".join(text_parts).strip()

        if not full_text:
            logger.warning("Transcription returned empty text.")
            return ""

        logger.info(f"Transcription complete: '{full_text[:100]}...' " if len(full_text) > 100 else f"Transcription: '{full_text}'")
        return full_text

    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise

    finally:
        # Clean up the temporary WAV file
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)
            logger.debug(f"Cleaned up temp file: {wav_path}")


def validate_audio_file(audio_path: str) -> tuple[bool, str]:
    """
    Validate that the audio file exists, has content, and is a supported format.

    Args:
        audio_path: Path to the audio file.

    Returns:
        (is_valid: bool, message: str)
    """
    SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}

    if not audio_path:
        return False, "No audio path provided."

    path = Path(audio_path)

    if not path.exists():
        return False, f"File does not exist: {audio_path}"

    if path.stat().st_size == 0:
        return False, "Audio file is empty (0 bytes)."

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        return False, f"Unsupported audio format: {path.suffix}. Supported: {SUPPORTED_FORMATS}"

    # Quick sanity check: try probing with ffprobe
    probe_cmd = ["ffprobe", "-v", "error", "-show_entries",
                  "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
                  str(path)]
    result = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        return False, "File does not appear to be a valid audio file (ffprobe failed)."

    duration_str = result.stdout.decode().strip()
    try:
        duration = float(duration_str)
        if duration < 0.5:
            return False, f"Audio too short ({duration:.2f}s). Please provide at least 0.5 seconds of audio."
    except ValueError:
        pass  # Can't parse duration, but file may still be fine

    return True, "Audio file is valid."
