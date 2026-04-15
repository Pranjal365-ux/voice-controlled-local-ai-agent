"""
agent/intent.py
---------------
Intent detection using a local Ollama LLM (phi3 model).
Classifies user commands into predefined intent categories.
"""

import json
import logging
import re
import requests

logger = logging.getLogger(__name__)

# Supported intent categories
VALID_INTENTS = {"create_file", "write_code", "summarize", "chat"}

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "phi3"

# System prompt for intent classification
INTENT_SYSTEM_PROMPT = """You are an intent classification engine for a voice-controlled AI agent.
Your ONLY job is to analyze user commands and return a JSON object.

Classify the user's command into EXACTLY ONE of these intents:
- "create_file"   : User wants to create a text file, note, document, or save content to a file.
- "write_code"    : User wants to write, generate, or create code (any programming language).
- "summarize"     : User wants to summarize, condense, or get key points from text.
- "chat"          : General conversation, questions, explanations, or anything else.

For compound commands (e.g., "write Python code and save it to a file"), pick the PRIMARY intent.
- If the primary action is generating code → "write_code"
- If the primary action is creating/saving a file (non-code) → "create_file"

RESPOND ONLY WITH A VALID JSON OBJECT. No explanation, no markdown, no extra text.

Format:
{
  "intent": "<one of the four intents>",
  "confidence": <float between 0.0 and 1.0>,
  "extracted_task": "<brief description of what the user wants to do>"
}

Examples:
- "Create a file called notes.txt with my shopping list" → {"intent": "create_file", "confidence": 0.97, "extracted_task": "Create notes.txt with shopping list"}
- "Write a Python script to sort a list" → {"intent": "write_code", "confidence": 0.99, "extracted_task": "Python script to sort a list"}
- "Summarize this paragraph about climate change" → {"intent": "summarize", "confidence": 0.98, "extracted_task": "Summarize climate change paragraph"}
- "What is the capital of France?" → {"intent": "chat", "confidence": 0.95, "extracted_task": "Answer geography question"}
"""


def detect_intent(transcribed_text: str) -> dict:
    """
    Send transcribed text to Ollama (phi3) for intent classification.

    Args:
        transcribed_text: The raw transcribed text from STT.

    Returns:
        A dict with keys: intent, confidence, extracted_task, raw_response

    Raises:
        ConnectionError: If Ollama is not running.
        ValueError: If the LLM returns unparseable output.
    """
    if not transcribed_text or not transcribed_text.strip():
        logger.warning("Empty text passed to intent detector.")
        return {
            "intent": "chat",
            "confidence": 0.0,
            "extracted_task": "Empty input received",
            "raw_response": ""
        }

    text = transcribed_text.strip()
    logger.info(f"Detecting intent for: '{text[:100]}'")

    # Check if Ollama is reachable
    _check_ollama_connection()

    # Warm up / keep model loaded in memory before classifying
    try:
        requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": [], "keep_alive": "10m"},
            timeout=10
        )
    except Exception:
        pass  # Non-fatal — proceed anyway

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"User command: {text}"}
        ],
        "stream": False,
        "keep_alive": "10m",  # Keep model hot for follow-up tool call
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 200
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=180  # Raised: model cold-start can take 60-90s
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Cannot connect to Ollama. Make sure it's running: `ollama serve`"
        )
    except requests.exceptions.Timeout:
        raise ConnectionError(
            "Ollama timed out (180s). The model may still be loading — "
            "try again in a moment, or run `ollama run mistral` in a terminal to pre-warm it."
        )
    except requests.exceptions.HTTPError as e:
        raise ConnectionError(f"Ollama HTTP error: {e}")

    raw_content = response.json().get("message", {}).get("content", "")
    logger.debug(f"Raw LLM response: {raw_content}")

    parsed = _parse_intent_response(raw_content, text)
    parsed["raw_response"] = raw_content
    return parsed


def _check_ollama_connection():
    """Verify Ollama server is running and phi3 is available."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()

        # Check if phi3 model is available (specifically the one we configured)
        models = [m["name"] for m in resp.json().get("models", [])]
        if not any(OLLAMA_MODEL in m for m in models):
            logger.warning(
                f"{OLLAMA_MODEL} model not found in Ollama. Available: {models}. "
                f"Run: ollama pull {OLLAMA_MODEL}"
            )
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Ollama is not running. Start it with: `ollama serve`\n"
            f"Then pull the model: `ollama pull {OLLAMA_MODEL}`"
        )


def _parse_intent_response(raw_content: str, original_text: str) -> dict:
    """
    Robustly parse the LLM's JSON response, with fallback heuristics.

    Args:
        raw_content: Raw string from the LLM.
        original_text: Original user text (for fallback classification).

    Returns:
        Dict with intent, confidence, extracted_task.
    """
    # Strategy 1: Try direct JSON parse
    try:
        cleaned = raw_content.strip()
        # Strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?", "", cleaned).strip().rstrip("`").strip()
        data = json.loads(cleaned)
        return _validate_and_normalize(data)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Find JSON object via regex
    json_match = re.search(r'\{[^{}]+\}', raw_content, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return _validate_and_normalize(data)
        except json.JSONDecodeError:
            pass

    # Strategy 3: Extract individual fields via regex
    intent_match = re.search(r'"intent"\s*:\s*"([^"]+)"', raw_content)
    confidence_match = re.search(r'"confidence"\s*:\s*([\d.]+)', raw_content)
    task_match = re.search(r'"extracted_task"\s*:\s*"([^"]+)"', raw_content)

    if intent_match:
        intent = intent_match.group(1).strip().lower()
        confidence = float(confidence_match.group(1)) if confidence_match else 0.6
        task = task_match.group(1) if task_match else original_text[:80]
        return _validate_and_normalize({
            "intent": intent,
            "confidence": confidence,
            "extracted_task": task
        })

    # Strategy 4: Rule-based fallback from keywords in original text
    logger.warning("LLM returned unparseable response. Using keyword fallback.")
    return _keyword_fallback(original_text)


def _validate_and_normalize(data: dict) -> dict:
    """Ensure intent is valid and fields are properly typed."""
    intent = str(data.get("intent", "chat")).strip().lower()

    # Normalize aliases
    aliases = {
        "file": "create_file",
        "create": "create_file",
        "code": "write_code",
        "coding": "write_code",
        "programming": "write_code",
        "summary": "summarize",
        "conversation": "chat",
        "general": "chat"
    }
    intent = aliases.get(intent, intent)

    if intent not in VALID_INTENTS:
        logger.warning(f"Unknown intent '{intent}', defaulting to 'chat'")
        intent = "chat"

    try:
        confidence = float(data.get("confidence", 0.7))
        confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
    except (TypeError, ValueError):
        confidence = 0.7

    task = str(data.get("extracted_task", "")).strip() or "Process user request"

    return {
        "intent": intent,
        "confidence": round(confidence, 3),
        "extracted_task": task
    }


def _keyword_fallback(text: str) -> dict:
    """Simple keyword-based intent classification as last resort."""
    text_lower = text.lower()

    code_keywords = {"code", "script", "function", "program", "python", "javascript",
                     "java", "c++", "write", "implement", "build", "class", "def", "algorithm",
                     "coding", "developer", "syntax", "add", "numbers", "function", "logic"}
    file_keywords = {"file", "save", "create", "note", "document", "txt", "write to",
                     "make a file", "store", "save as"}
    summarize_keywords = {"summarize", "summary", "tldr", "shorten", "condense",
                          "key points", "brief", "overview", "bullet"}

    # Calculate scores with higher weights for strong coding signals
    code_score = sum(2 if kw in {"python", "code", "script", "write"} else 1 
                     for kw in code_keywords if kw in text_lower)
    file_score = sum(1 for kw in file_keywords if kw in text_lower)
    summarize_score = sum(1 for kw in summarize_keywords if kw in text_lower)

    # Bias: code takes priority over file if both match
    scores = {
        "write_code": code_score,
        "create_file": file_score,
        "summarize": summarize_score,
        "chat": 0.5  # Default fallback score
    }

    best_intent = max(scores, key=scores.get)
    best_score = scores[best_intent]

    if best_score <= 0:
        best_intent = "chat"
        confidence = 0.5
    else:
        confidence = min(0.5 + best_score * 0.1, 0.85)

    return {
        "intent": best_intent,
        "confidence": round(confidence, 3),
        "extracted_task": text[:100]
    }
