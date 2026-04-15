"""
agent/pipeline.py
-----------------
Main orchestration pipeline for the Voice AI Agent.
Connects STT → Intent Detection → Tool Execution in sequence,
with structured result objects and comprehensive error handling.
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from agent import stt, intent, tools

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """
    Structured result object returned by the pipeline.
    Each field maps to a section in the Streamlit UI.
    """
    # Stage 1: Transcription
    transcribed_text: str = ""
    transcription_time: float = 0.0

    # Stage 2: Intent
    intent: str = ""
    intent_confidence: float = 0.0
    extracted_task: str = ""
    intent_time: float = 0.0

    # Stage 3: Tool output
    action_taken: str = ""
    tool_output: dict = field(default_factory=dict)
    tool_time: float = 0.0

    # Overall
    success: bool = False
    error_message: str = ""
    total_time: float = 0.0

    def to_dict(self) -> dict:
        """Convert to plain dict for JSON serialization / display."""
        return {
            "transcribed_text": self.transcribed_text,
            "transcription_time": round(self.transcription_time, 2),
            "intent": self.intent,
            "intent_confidence": self.intent_confidence,
            "extracted_task": self.extracted_task,
            "intent_time": round(self.intent_time, 2),
            "action_taken": self.action_taken,
            "tool_output": self.tool_output,
            "tool_time": round(self.tool_time, 2),
            "success": self.success,
            "error_message": self.error_message,
            "total_time": round(self.total_time, 2),
        }


def run_pipeline(audio_path: str, whisper_model: str = "base") -> PipelineResult:
    """
    Execute the full Voice AI Agent pipeline:
      1. Validate audio file
      2. Transcribe audio to text (faster-whisper)
      3. Detect intent (Ollama/Mistral)
      4. Execute appropriate tool
      5. Return structured PipelineResult

    Args:
        audio_path: Path to the input audio file.
        whisper_model: Whisper model size for STT (tiny/base/small/medium/large-v2).

    Returns:
        PipelineResult with all stage outputs populated.
    """
    result = PipelineResult()
    pipeline_start = time.time()

    # ── Stage 0: Validate audio ──────────────────────────────────────────
    logger.info(f"[Pipeline] Starting | audio: {audio_path}")
    is_valid, validation_msg = stt.validate_audio_file(audio_path)
    if not is_valid:
        logger.error(f"[Pipeline] Audio validation failed: {validation_msg}")
        result.error_message = f"Invalid audio: {validation_msg}"
        result.total_time = time.time() - pipeline_start
        return result

    # ── Stage 1: Speech-to-Text ──────────────────────────────────────────
    logger.info("[Pipeline] Stage 1: Transcription")
    t0 = time.time()
    try:
        transcribed = stt.transcribe(audio_path, model_size=whisper_model)
        result.transcription_time = time.time() - t0

        if not transcribed or not transcribed.strip():
            result.error_message = (
                "No speech detected in the audio. "
                "Please ensure your audio contains clear speech."
            )
            result.total_time = time.time() - pipeline_start
            return result

        result.transcribed_text = transcribed.strip()
        logger.info(f"[Pipeline] Transcription: '{result.transcribed_text[:80]}'")

    except FileNotFoundError as e:
        result.error_message = str(e)
        result.total_time = time.time() - pipeline_start
        return result
    except RuntimeError as e:
        result.error_message = f"Transcription failed: {e}"
        result.total_time = time.time() - pipeline_start
        return result

    # ── Stage 2: Intent Detection ─────────────────────────────────────────
    logger.info("[Pipeline] Stage 2: Intent Detection")
    t0 = time.time()
    try:
        intent_result = intent.detect_intent(result.transcribed_text)
        result.intent = intent_result["intent"]
        result.intent_confidence = intent_result["confidence"]
        result.extracted_task = intent_result["extracted_task"]
        logger.info(
            f"[Pipeline] Intent: {result.intent} "
            f"(confidence: {result.intent_confidence:.2f})"
        )
    except ConnectionError as e:
        result.intent_time = time.time() - t0
        result.total_time = time.time() - pipeline_start
        result.error_message = str(e)
        return result
    except Exception as e:
        logger.error(f"[Pipeline] Intent detection error: {e}", exc_info=True)
        result.intent = "chat"
        result.intent_confidence = 0.0
        result.extracted_task = result.transcribed_text[:100]
        logger.warning("[Pipeline] Fell back to 'chat' intent due to error.")
    finally:
        result.intent_time = time.time() - t0

    # ── Stage 3: Tool Execution ───────────────────────────────────────────
    logger.info(f"[Pipeline] Stage 3: Executing tool for intent '{result.intent}'")
    t0 = time.time()
    try:
        tool_output = _dispatch_tool(
            intent=result.intent,
            task_description=result.extracted_task,
            transcribed_text=result.transcribed_text
        )
        result.tool_output = tool_output
        result.action_taken = _describe_action(result.intent, tool_output)
        result.success = True
        logger.info(f"[Pipeline] Tool execution successful: {result.action_taken}")
    except ConnectionError as e:
        result.error_message = str(e)
    except Exception as e:
        logger.error(f"[Pipeline] Tool execution error: {e}", exc_info=True)
        result.error_message = f"Tool execution failed: {str(e)}"
    finally:
        result.tool_time = time.time() - t0

    # ── Final timing ──────────────────────────────────────────────────────
    result.total_time = time.time() - pipeline_start
    logger.info(f"[Pipeline] Complete in {result.total_time:.2f}s | success={result.success}")
    return result


def _dispatch_tool(intent: str, task_description: str, transcribed_text: str) -> dict:
    """
    Route to the correct tool based on intent.

    Args:
        intent: One of create_file, write_code, summarize, chat.
        task_description: Brief task description from intent detection.
        transcribed_text: Full user transcribed text.

    Returns:
        Tool output dict.

    Raises:
        ValueError: If intent is unrecognized.
    """
    dispatch_map = {
        "create_file": tools.create_file,
        "write_code": tools.write_code,
        "summarize": tools.summarize,
        "chat": tools.chat,
    }

    tool_fn = dispatch_map.get(intent)
    if tool_fn is None:
        logger.warning(f"Unknown intent '{intent}', defaulting to chat.")
        tool_fn = tools.chat

    return tool_fn(
        task_description=task_description,
        transcribed_text=transcribed_text
    )


def _describe_action(intent: str, tool_output: dict) -> str:
    """
    Generate a human-readable description of the action taken.

    Args:
        intent: The detected intent.
        tool_output: Output from the tool function.

    Returns:
        Action description string.
    """
    descriptions = {
        "create_file": lambda o: f"Created file '{o.get('filename', 'unknown')}' in output/",
        "write_code": lambda o: f"Generated {o.get('language', 'code')} and saved to 'output/{o.get('filename', 'file')}'",
        "summarize": lambda o: "Summarized the provided text",
        "chat": lambda o: "Generated conversational response",
    }

    fn = descriptions.get(intent, lambda o: "Processed request")
    try:
        return fn(tool_output)
    except Exception:
        return "Processed request"


def run_text_pipeline(text: str) -> PipelineResult:
    """
    Run the pipeline with direct text input (skipping STT).
    Useful for testing and debugging without audio.

    Args:
        text: User text input.

    Returns:
        PipelineResult with transcription stage skipped.
    """
    result = PipelineResult()
    pipeline_start = time.time()

    result.transcribed_text = text.strip()
    result.transcription_time = 0.0

    if not result.transcribed_text:
        result.error_message = "Empty text input."
        result.total_time = time.time() - pipeline_start
        return result

    # Intent Detection
    t0 = time.time()
    try:
        intent_result = intent.detect_intent(result.transcribed_text)
        result.intent = intent_result["intent"]
        result.intent_confidence = intent_result["confidence"]
        result.extracted_task = intent_result["extracted_task"]
    except ConnectionError as e:
        result.intent_time = time.time() - t0
        result.error_message = str(e)
        result.total_time = time.time() - pipeline_start
        return result
    except Exception as e:
        result.intent = "chat"
        result.intent_confidence = 0.0
        result.extracted_task = result.transcribed_text[:100]
    finally:
        result.intent_time = time.time() - t0

    # Tool Execution
    t0 = time.time()
    try:
        tool_output = _dispatch_tool(
            intent=result.intent,
            task_description=result.extracted_task,
            transcribed_text=result.transcribed_text
        )
        result.tool_output = tool_output
        result.action_taken = _describe_action(result.intent, tool_output)
        result.success = True
    except Exception as e:
        result.error_message = str(e)
    finally:
        result.tool_time = time.time() - t0

    result.total_time = time.time() - pipeline_start
    return result
