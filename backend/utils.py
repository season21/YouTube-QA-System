"""
backend/utils.py
Utility functions: URL parsing, timestamp formatting, text cleaning
"""

import re
import logging
from urllib.parse import urlparse, parse_qs
from typing import Optional

logger = logging.getLogger(__name__)


# ─── YouTube URL Utilities ────────────────────────────────────────────────────

def validate_youtube_url(url: str) -> bool:
    """Return True if the URL looks like a valid YouTube video URL."""
    patterns = [
        r"^https?://(www\.)?youtube\.com/watch\?.*v=[\w-]+",
        r"^https?://youtu\.be/[\w-]+",
        r"^https?://(www\.)?youtube\.com/shorts/[\w-]+",
        r"^https?://m\.youtube\.com/watch\?.*v=[\w-]+",
    ]
    return any(re.match(p, url.strip()) for p in patterns)


def extract_video_id(url: str) -> Optional[str]:
    """
    Extract the YouTube video ID from a URL.

    Handles:
      - https://www.youtube.com/watch?v=VIDEO_ID
      - https://youtu.be/VIDEO_ID
      - https://www.youtube.com/shorts/VIDEO_ID
      - URLs with extra query params
    """
    url = url.strip()

    # youtu.be short links
    match = re.match(r"https?://youtu\.be/([\w-]+)", url)
    if match:
        return match.group(1)

    # shorts
    match = re.match(r"https?://(?:www\.)?youtube\.com/shorts/([\w-]+)", url)
    if match:
        return match.group(1)

    # standard watch URL
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    if "v" in qs:
        return qs["v"][0]

    logger.warning(f"Could not extract video ID from: {url}")
    return None


def make_youtube_timestamp_url(video_id: str, seconds: int) -> str:
    """Return a YouTube URL that jumps to a specific second."""
    return f"https://www.youtube.com/watch?v={video_id}&t={seconds}"


# ─── Timestamp Formatting ─────────────────────────────────────────────────────

def seconds_to_mmss(seconds: float) -> str:
    """Convert float seconds → 'mm:ss' string. e.g. 125.3 → '2:05'"""
    total = int(seconds)
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


def seconds_to_hhmmss(seconds: float) -> str:
    """Convert float seconds → 'hh:mm:ss' string for longer videos."""
    total = int(seconds)
    h, remainder = divmod(total, 3600)
    m, s = divmod(remainder, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_timestamp(seconds: float) -> str:
    """Format a timestamp for display, using hh:mm:ss for long videos."""
    return seconds_to_hhmmss(seconds) if seconds >= 3600 else seconds_to_mmss(seconds)


# ─── Text Cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean raw transcript text:
      - Normalize whitespace
      - Remove filler characters / artifacts
      - Strip leading/trailing spaces
    """
    # Remove non-printable characters except newlines
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Collapse multiple spaces / tabs
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse multiple newlines to a single space (transcript is one flow)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Lightweight tokenizer for BM25:
      - Lowercase
      - Extract alphanumeric tokens (handles contractions roughly)
      - Remove pure stopwords to improve precision
    """
    STOPWORDS = {
        "a","an","the","and","or","but","in","on","at","to","for","of","is",
        "it","its","this","that","are","was","were","be","been","have","has",
        "do","does","did","will","would","could","should","may","might","i",
        "you","he","she","we","they","my","your","his","her","our","their",
        "what","which","who","how","when","where","why","not","no","so","if",
        "as","by","with","from","into","about","like","than","more","there",
    }
    tokens = re.findall(r"\b[a-z][a-z0-9']*\b", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def chunk_transcript(
    transcript: list[dict],
    chunk_size: int = 5,
    overlap: int = 1,
) -> list[dict]:
    """
    Group transcript segments into overlapping chunks.

    Args:
        transcript:  List of {'text': str, 'start': float, 'duration': float}
                     from youtube-transcript-api.
        chunk_size:  Number of segments per chunk.
        overlap:     Number of segments to overlap between chunks.

    Returns:
        List of dicts:
            {
              'text':     str,           # Cleaned combined text
              'start':    float,         # Start time of first segment (seconds)
              'end':      float,         # End time of last segment (seconds)
              'chunk_id': int,
            }
    """
    if not transcript:
        raise ValueError("Empty transcript — nothing to chunk.")

    chunks = []
    step = max(1, chunk_size - overlap)

    for i in range(0, len(transcript), step):
        window = transcript[i: i + chunk_size]
        if not window:
            continue

        text = clean_text(" ".join(seg["text"] for seg in window))
        start = window[0]["start"]
        last_seg = window[-1]
        end = last_seg["start"] + last_seg.get("duration", 0)

        chunks.append({
            "text": text,
            "start": start,
            "end": end,
            "chunk_id": len(chunks),
        })

    logger.info(f"Created {len(chunks)} chunks from {len(transcript)} segments.")
    return chunks


def format_duration(total_seconds: float) -> str:
    """Human-friendly duration string for the sidebar stats."""
    h = int(total_seconds // 3600)
    m = int((total_seconds % 3600) // 60)
    s = int(total_seconds % 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"
