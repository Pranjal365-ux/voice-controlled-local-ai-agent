"""
agent/tools.py
--------------
Tool execution module for the Voice AI Agent.
Handles: file creation, code writing, summarization, and chat responses.
All file operations are sandboxed to the output/ directory.
"""

import logging
import os
import re
import requests
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Sandboxed output directory — ALL file writes go here
OUTPUT_DIR = Path("output")

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "phi3"


def ensure_output_dir():
    """Create the output/ directory if it doesn't exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.debug(f"Output directory ensured: {OUTPUT_DIR.resolve()}")


def _safe_filename(name: str) -> str:
    """
    Sanitize a filename to prevent path traversal and invalid characters.

    - Strips directory separators (prevents ../../etc/passwd style attacks)
    - Replaces spaces and special chars with underscores
    - Limits length to 100 characters
    """
    # Remove any directory traversal components
    name = os.path.basename(name)
    # Replace dangerous characters
    name = re.sub(r'[^\w\-.]', '_', name)
    # Collapse multiple underscores
    name = re.sub(r'_+', '_', name).strip('_')
    # Limit length
    name = name[:100]
    return name or "output_file"


def _safe_output_path(filename: str) -> Path:
    """
    Build a safe output path inside the output/ directory.
    Ensures no path escapes the sandbox.

    Args:
        filename: Desired filename (will be sanitized).

    Returns:
        Absolute Path inside output/.

    Raises:
        ValueError: If the resolved path escapes output/.
    """
    ensure_output_dir()
    safe_name = _safe_filename(filename)
    candidate = (OUTPUT_DIR / safe_name).resolve()
    base = OUTPUT_DIR.resolve()

    # Security check: resolved path must be inside output/
    if not str(candidate).startswith(str(base)):
        raise ValueError(f"Path traversal detected! '{filename}' resolves outside output/.")

    return candidate


def _auto_filename(prefix: str, extension: str) -> str:
    """Generate a timestamped filename to avoid overwriting."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}.{extension}"


def _query_ollama(prompt: str, system: str = "", max_tokens: int = 1000) -> str:
    """
    Query Ollama with a prompt and return the response text.

    Args:
        prompt: User message.
        system: Optional system prompt.
        max_tokens: Maximum tokens to generate.

    Returns:
        Response text from the model.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",  # Keep model in RAM between calls
        "options": {
            "temperature": 0.7,
            "num_predict": max_tokens
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=300  # 5 min: code generation on CPU can be slow
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "").strip()
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Ollama is not running. Start with: `ollama serve`")
    except requests.exceptions.Timeout:
        raise ConnectionError("Ollama timed out (300s). Try a simpler request or use a smaller model.")


# ─────────────────────────────────────────────
#  TOOL 1: Create File
# ─────────────────────────────────────────────

def create_file(task_description: str, transcribed_text: str) -> dict:
    """
    Generate content for a file and save it inside output/.

    Uses LLM to generate appropriate content based on the user's request,
    then saves it to a safely named file.

    Args:
        task_description: Brief description from intent detection.
        transcribed_text: Full transcribed user command.

    Returns:
        dict with: filepath, content, message
    """
    logger.info(f"[Tool] create_file | task: {task_description}")

    system_prompt = """You are a helpful assistant that creates file content.
The user wants to create a file. Generate appropriate, clean, and well-formatted content.
Respond with ONLY the file content — no commentary, no markdown fences, no explanations.
If the user specifies a filename, acknowledge it. Otherwise, generate suitable content."""

    # Ask LLM to generate the content
    content = _query_ollama(
        prompt=f"Create file content for this request: {transcribed_text}",
        system=system_prompt,
        max_tokens=800
    )

    if not content:
        content = f"File created on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{transcribed_text}"

    # Try to extract a filename from the user's command
    filename = _extract_filename_from_text(transcribed_text)
    if not filename:
        filename = _auto_filename("note", "txt")

    filepath = _safe_output_path(filename)

    # Avoid overwriting: if file exists, add timestamp suffix
    if filepath.exists():
        stem = filepath.stem
        suffix = filepath.suffix
        filepath = _safe_output_path(f"{stem}_{datetime.now().strftime('%H%M%S')}{suffix}")

    filepath.write_text(content, encoding="utf-8")
    logger.info(f"File created: {filepath}")

    return {
        "filepath": str(filepath),
        "filename": filepath.name,
        "content": content,
        "message": f"✅ File '{filepath.name}' created successfully in output/"
    }


def _extract_filename_from_text(text: str) -> str:
    """
    Try to extract a filename mentioned in the user's text.
    e.g., "create a file called notes.txt" → "notes.txt"
    """
    patterns = [
        r'(?:called|named|as|file)\s+["\']?([\w\-]+\.?\w*)["\']?',
        r'(?:save|write)\s+(?:it\s+)?(?:to|as|in)\s+["\']?([\w\-]+\.\w+)["\']?',
        r'([\w\-]+\.(?:txt|md|csv|json|yaml|xml|html))',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return ""


# ─────────────────────────────────────────────
#  TOOL 2: Write Code
# ─────────────────────────────────────────────

def write_code(task_description: str, transcribed_text: str) -> dict:
    """
    Generate code based on the user's request and save to output/.

    Args:
        task_description: Brief description from intent detection.
        transcribed_text: Full transcribed user command.

    Returns:
        dict with: filepath, code, language, message
    """
    logger.info(f"[Tool] write_code | task: {task_description}")

    system_prompt = """You are an expert software engineer. Generate clean, working, well-commented code.
The user has requested code. Follow these rules:
1. Write only the code — no prose explanation outside comments.
2. Include meaningful inline comments.
3. Handle edge cases and errors gracefully.
4. Use best practices for the language.
5. Do NOT wrap code in markdown fences — return raw code only."""

    code = _query_ollama(
        prompt=f"Write code for this request: {transcribed_text}",
        system=system_prompt,
        max_tokens=1500
    )

    # Clean up any accidental markdown fences
    code = _strip_code_fences(code)

    if not code.strip():
        code = f"# Code generation failed\n# Request: {transcribed_text}\n"

    # Detect programming language to pick the right extension
    language, extension = _detect_language(transcribed_text, code)

    # Build filename
    filename = _extract_filename_from_text(transcribed_text)
    if filename and not any(filename.endswith(ext) for ext in [".py", ".js", ".ts", ".java", ".cpp", ".go", ".rs"]):
        filename = ""  # Ignore filename if it has wrong extension

    if not filename:
        prefix = re.sub(r'\W+', '_', task_description[:30]).strip('_').lower() or "generated_code"
        filename = _auto_filename(prefix, extension)

    filepath = _safe_output_path(filename)

    if filepath.exists():
        stem = filepath.stem
        suffix = filepath.suffix
        filepath = _safe_output_path(f"{stem}_{datetime.now().strftime('%H%M%S')}{suffix}")

    filepath.write_text(code, encoding="utf-8")
    logger.info(f"Code file created: {filepath}")

    return {
        "filepath": str(filepath),
        "filename": filepath.name,
        "code": code,
        "language": language,
        "message": f"✅ {language} code saved to 'output/{filepath.name}'"
    }


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences from LLM output."""
    text = re.sub(r'^```[\w]*\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n?```$', '', text, flags=re.MULTILINE)
    return text.strip()


def _detect_language(user_text: str, code: str) -> tuple[str, str]:
    """
    Detect the programming language from user text and code content.

    Returns:
        (language_name, file_extension)
    """
    text_lower = user_text.lower()

    language_map = {
        "python": ("Python", "py"),
        "javascript": ("JavaScript", "js"),
        "typescript": ("TypeScript", "ts"),
        "java": ("Java", "java"),
        "c++": ("C++", "cpp"),
        "cpp": ("C++", "cpp"),
        "c#": ("C#", "cs"),
        "csharp": ("C#", "cs"),
        "go": ("Go", "go"),
        "rust": ("Rust", "rs"),
        "ruby": ("Ruby", "rb"),
        "php": ("PHP", "php"),
        "swift": ("Swift", "swift"),
        "kotlin": ("Kotlin", "kt"),
        "bash": ("Bash", "sh"),
        "shell": ("Shell", "sh"),
        "sql": ("SQL", "sql"),
        "html": ("HTML", "html"),
        "css": ("CSS", "css"),
        "r": ("R", "r"),
    }

    for keyword, (lang, ext) in language_map.items():
        if keyword in text_lower:
            return lang, ext

    # Try to detect from code content
    if "def " in code or "import " in code or "print(" in code:
        return "Python", "py"
    if "function " in code or "const " in code or "let " in code:
        return "JavaScript", "js"
    if "public class" in code or "System.out" in code:
        return "Java", "java"
    if "#include" in code:
        return "C++", "cpp"

    # Default to Python
    return "Python", "py"


# ─────────────────────────────────────────────
#  TOOL 3: Summarize
# ─────────────────────────────────────────────

def summarize(task_description: str, transcribed_text: str) -> dict:
    """
    Summarize the text provided by the user.

    Args:
        task_description: Brief description from intent detection.
        transcribed_text: Full transcribed user command (may contain text to summarize).

    Returns:
        dict with: summary, key_points, message
    """
    logger.info(f"[Tool] summarize | task: {task_description}")

    system_prompt = """You are an expert summarizer. Given text, provide:
1. A concise summary (2-4 sentences)
2. 3-5 bullet-point key takeaways

Format your response EXACTLY as:
SUMMARY:
<your summary here>

KEY POINTS:
• <point 1>
• <point 2>
• <point 3>"""

    # The text to summarize is the transcribed input
    # (In a real scenario, user might say "summarize: [long text]")
    response = _query_ollama(
        prompt=f"Please summarize the following:\n\n{transcribed_text}",
        system=system_prompt,
        max_tokens=600
    )

    if not response:
        response = f"SUMMARY:\nUnable to generate summary.\n\nKEY POINTS:\n• {transcribed_text[:200]}"

    # Parse summary and key points from response
    summary, key_points = _parse_summary_response(response, transcribed_text)

    return {
        "summary": summary,
        "key_points": key_points,
        "full_response": response,
        "message": "✅ Summarization complete"
    }


def _parse_summary_response(response: str, fallback: str) -> tuple[str, list[str]]:
    """Parse the structured summary response from the LLM."""
    summary = ""
    key_points = []

    # Extract SUMMARY section
    summary_match = re.search(r'SUMMARY:\s*\n(.*?)(?=KEY POINTS:|$)', response, re.DOTALL | re.IGNORECASE)
    if summary_match:
        summary = summary_match.group(1).strip()

    # Extract KEY POINTS section
    kp_match = re.search(r'KEY POINTS:\s*\n(.*?)$', response, re.DOTALL | re.IGNORECASE)
    if kp_match:
        points_text = kp_match.group(1).strip()
        key_points = [
            line.lstrip('•-*123456789. ').strip()
            for line in points_text.split('\n')
            if line.strip() and line.strip() not in ('•', '-', '*')
        ]

    if not summary:
        summary = response[:300].strip() or fallback[:200]

    if not key_points:
        key_points = ["No key points extracted"]

    return summary, key_points


# ─────────────────────────────────────────────
#  TOOL 4: Chat
# ─────────────────────────────────────────────

def chat(task_description: str, transcribed_text: str) -> dict:
    """
    General conversational response to the user's query.

    Args:
        task_description: Brief description from intent detection.
        transcribed_text: Full transcribed user command.

    Returns:
        dict with: response, message
    """
    logger.info(f"[Tool] chat | task: {task_description}")

    system_prompt = """You are a helpful, friendly, and knowledgeable AI assistant.
You are being accessed via voice — so respond in a natural, conversational way.
Keep responses clear and concise unless the user asks for detail.
You run entirely on the user's local machine for privacy."""

    response = _query_ollama(
        prompt=transcribed_text,
        system=system_prompt,
        max_tokens=1000
    )

    if not response:
        response = "I'm sorry, I couldn't generate a response. Please try again."

    return {
        "response": response,
        "message": "✅ Response generated"
    }
