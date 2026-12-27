"""
Session-summarizer plugin for Opti-Oignon.

Sums each conversation up with its own sentences, the most telling ones
(sentence scoring); no model is asked. Every N answers, a background
thread does it; /summary brings it up to date.

Commands:
    /summary    View the current session summary
    /summary reset   Reset summary and message counter

Never blocks user interaction -- summary generation runs in a
background thread.
"""

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from typing import Any

__plugin_name__: str = "session-summarizer"
__plugin_version__: str = "1.1.0"

logger = logging.getLogger(__name__)

# =========================================================================
# Configuration defaults
# =========================================================================

_DEFAULT_INTERVAL = 5
_DEFAULT_MAX_SUMMARY_LENGTH = 300

# =========================================================================
# Module-level state
# =========================================================================

_state_lock = threading.Lock()

@dataclass
class _Session:
    """What one conversation said, and its summary."""

    count: int = 0
    summary: str = ""
    in_progress: bool = False
    said: list[dict[str, str]] = field(default_factory=list)
    summed_at: int = 0


# By conversation: one is never summed up in another. The oldest goes first.
_sessions: dict[str, _Session] = {}
_MAX_SESSIONS = 50
_MAX_SAID = 200


def _session_of(ctx: Any) -> _Session:
    """The conversation's session, made when it is new. The caller holds ``_state_lock``."""
    key = getattr(ctx, "conversation_id", None) or ""
    session = _sessions.pop(key, None) or _Session()
    _sessions[key] = session
    while len(_sessions) > _MAX_SESSIONS:
        del _sessions[next(iter(_sessions))]
    return session


# =========================================================================
# Extractive summarization (self-contained, no external deps)
# =========================================================================

_SENTENCE_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\d\"'])"
    r"|(?<=[.!?])\s*\n",
)

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.DOTALL)

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "shall", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "this", "that", "these", "those", "it", "its", "and", "but",
    "or", "not", "if", "then", "when", "where", "how", "what",
    "which", "who", "also", "just", "about", "more", "some",
    "than", "very", "all", "each", "both", "few", "most", "other",
    "such", "there", "here", "they", "them", "their", "you", "your",
    "we", "our", "use", "using", "used", "i", "me", "my",
})


def _count_words(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    clean = _CODE_BLOCK_RE.sub("", text)
    clean = re.sub(r"^#{1,6}\s+", "", clean, flags=re.MULTILINE)
    sentences = _SENTENCE_RE.split(clean)
    result: list[str] = []
    for sent in sentences:
        parts = sent.split("\n\n")
        for part in parts:
            stripped = part.strip()
            if stripped and _count_words(stripped) >= 3:
                result.append(stripped)
    return result


def _extract_keywords(text: str, top_n: int = 15) -> set[str]:
    """Extract important keywords by frequency."""
    words = re.findall(r"[a-z]{3,}", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in _STOP_WORDS:
            freq[w] = freq.get(w, 0) + 1
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return {w for w, _ in sorted_words[:top_n]}


def _score_sentence(
    sent: str,
    index: int,
    total: int,
    keywords: set[str],
    avg_length: float,
) -> float:
    """Score a sentence for summary inclusion."""
    # Position score (U-shaped: high at start and end)
    if total <= 1:
        pos = 1.0
    else:
        position = index / (total - 1)
        pos = 0.5 + 2.0 * (position - 0.5) ** 2

    # Keyword density
    words = set(re.findall(r"[a-z]+", sent.lower()))
    kw = min(len(words & keywords) / max(len(keywords), 1), 1.0) if keywords else 0.0

    # Length score (Gaussian penalty for deviation from average)
    wc = _count_words(sent)
    ratio = wc / avg_length if avg_length > 0 else 1.0
    length = math.exp(-0.5 * (ratio - 1.0) ** 2)

    return (0.3 * pos) + (0.4 * kw) + (0.3 * length)


def extractive_summarize(
    text: str,
    max_sentences: int = 3,
) -> str:
    """Generate an extractive summary of the text.

    Scores sentences by position, keyword density, and length,
    then selects the top-scoring sentences.

    Parameters
    ----------
    text : str
        Text to summarize.
    max_sentences : int
        Maximum number of sentences in the summary.

    Returns
    -------
    str
        Summary text.
    """
    sentences = _split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences) if sentences else ""

    keywords = _extract_keywords(text)
    total = len(sentences)
    lengths = [_count_words(s) for s in sentences]
    avg_length = sum(lengths) / total if total > 0 else 10.0

    scored = [
        (_score_sentence(s, i, total, keywords, avg_length), i, s)
        for i, s in enumerate(sentences)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    top = scored[:max_sentences]
    top.sort(key=lambda x: x[1])  # restore original order

    return " ".join(sent for _, _, sent in top)


# =========================================================================
# Summary generation (background)
# =========================================================================


def _build_conversation_text(buffer: list[dict[str, str]]) -> str:
    """Build a single text from conversation buffer for summarization.

    Parameters
    ----------
    buffer : list[dict]
        List of message dicts with 'role' and 'content' keys.

    Returns
    -------
    str
        Combined conversation text.
    """
    parts: list[str] = []
    for msg in buffer:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if content.strip():
            parts.append(f"{role}: {content.strip()}")
    return "\n\n".join(parts)


def _summarize(session: _Session, said: list[dict[str, str]], max_words: int) -> None:
    """Sum ``said`` up into the session, in a thread of its own: its own sentences, the most telling ones."""
    try:
        text = _build_conversation_text(said)
        if not text.strip():
            return
        # About 15 words a sentence.
        words = extractive_summarize(text, max_sentences=max(2, max_words // 15)).split()
        summary = " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")
        with _state_lock:
            session.summary = summary
    except Exception as exc:
        logger.warning("Summary generation failed: %s", exc)
    finally:
        with _state_lock:
            session.in_progress = False


def trigger_summary(ctx: Any, session: _Session, force: bool = False) -> None:
    """Sum the session up when its interval is reached, or now when ``force`` says so."""
    config = ctx.config or {}
    interval = config.get("interval", _DEFAULT_INTERVAL)
    max_words = config.get("max_summary_length", _DEFAULT_MAX_SUMMARY_LENGTH)
    with _state_lock:
        due = force or (session.count % max(1, int(interval)) == 0 and session.count != session.summed_at)
        if session.in_progress or not due:
            return
        said = list(session.said)
        session.in_progress = True
        session.summed_at = session.count
    threading.Thread(target=_summarize, args=(session, said, max_words), daemon=True, name="session-summarizer").start()


# =========================================================================
# Command parsing
# =========================================================================

_CMD_SUMMARY = re.compile(r"^/summary\s*$")
_CMD_SUMMARY_RESET = re.compile(r"^/summary\s+reset\s*$")


# =========================================================================
# Hook implementations
# =========================================================================


def hook_post_inference(ctx: Any) -> dict[str, Any] | None:
    """Post-inference hook: keep the exchange, and sum the conversation up at each interval. Changes no answer."""
    question = ctx.data.get("message", "") or ctx.data.get("prompt", "")
    response = ctx.data.get("response", "")
    with _state_lock:
        session = _session_of(ctx)
        for role, words in (("user", question), ("assistant", response)):
            if words:
                session.said.append({"role": role, "content": words})
        del session.said[:-_MAX_SAID]
        session.count += 1
    trigger_summary(ctx, session)
    return None


def hook_tool_call(ctx: Any) -> dict[str, Any] | None:
    """Tool call hook: handle /summary commands.

    /summary       -- display this conversation's summary, made at once when there is none yet
    /summary reset -- forget it and what it was made from
    """
    user_input = (ctx.data.get("user_input", "") or ctx.data.get("prompt", "")).strip()

    if _CMD_SUMMARY_RESET.match(user_input):
        with _state_lock:
            _sessions.pop(getattr(ctx, "conversation_id", None) or "", None)
        return {"response": "The summary of this conversation starts again.", "handled": True}

    if not _CMD_SUMMARY.match(user_input):
        return None
    with _state_lock:
        session = _session_of(ctx)
        count, said = session.count, list(session.said)
        summary, summed_at = session.summary, session.summed_at
    if not count:
        return {"response": "Nothing to sum up yet: this plugin reads the answers given while it is on.", "handled": True}
    if not summary or summed_at != count:
        max_words = (ctx.config or {}).get("max_summary_length", _DEFAULT_MAX_SUMMARY_LENGTH)
        _summarize(session, said, max_words)
        with _state_lock:
            session.summed_at, summary = count, session.summary
    answers = "1 answer" if count == 1 else f"{count} answers"
    return {"response": f"**Summary of this conversation** ({answers})\n\n{summary}", "handled": True}


# =========================================================================
# Hook registry
# =========================================================================

HOOKS = {
    "post_inference": hook_post_inference,
    "tool_call": hook_tool_call,
}


def init() -> None:
    """Plugin initialization."""
    pass


def shutdown() -> None:
    """Plugin shutdown: forget every conversation."""
    with _state_lock:
        _sessions.clear()
