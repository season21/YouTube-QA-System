"""
backend/pipeline.py
QAPipeline: transcript → chunks → retriever → answer generation
"""
# import sys
# from youtube_transcript_api import YouTubeTranscriptApi

# print("PYTHON:", sys.executable)
# print("METHODS:", dir(YouTubeTranscriptApi))


import logging
import re
from typing import Optional
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from backend.retriever import HybridRetriever
from backend.utils import (
    extract_video_id,
    chunk_transcript,
    seconds_to_mmss,
    format_duration,
)

logger = logging.getLogger(__name__)

# Generator is loaded once per Python process
_GENERATOR = None
GENERATOR_MODEL = "google/flan-t5-small"


def get_generator():
    """Load Flan-T5 directly, without relying on a Transformers pipeline task."""
    global _GENERATOR
    if _GENERATOR is None:
        logger.info(f"Loading generation model: {GENERATOR_MODEL}")
        tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL)
        model.eval()
        _GENERATOR = (tokenizer, model)
        logger.info("Generation model loaded.")
    return _GENERATOR


class QAPipeline:
    """
    End-to-end pipeline:
      1. Fetch YouTube transcript
      2. Clean + chunk with timestamps
      3. Build HybridRetriever (FAISS + BM25)
      4. Given a query, retrieve context + generate answer
    """

    def __init__(self):
        self.retriever: Optional[HybridRetriever] = None
        self.video_id: Optional[str] = None
        self.chunks: list[dict] = []

    # ─── Video Loading ─────────────────────────────────────────────────────────

    def load_video(self, url: str) -> dict:
        """
        Fetch transcript, chunk it, build the retriever.

        Returns a metadata dict for display in the sidebar.
        Raises ValueError / RuntimeError with user-friendly messages.
        """
        video_id = extract_video_id(url)
        if not video_id:
            raise ValueError("Could not extract a video ID from the URL.")

        self.video_id = video_id

        # ── Fetch transcript ──────────────────────────────────────────────────
        transcript = self._fetch_transcript(video_id)

        # ── Chunk with overlap ────────────────────────────────────────────────
        self.chunks = chunk_transcript(transcript, chunk_size=5, overlap=1)

        # ── Build retriever ───────────────────────────────────────────────────
        self.retriever = HybridRetriever(self.chunks)

        # ── Metadata ─────────────────────────────────────────────────────────
        total_seconds = max(
            (seg["start"] + seg.get("duration", 0) for seg in transcript),
            default=0,
        )
        return {
            "num_chunks": len(self.chunks),
            "num_segments": len(transcript),
            "duration": format_duration(total_seconds),
            "video_id": video_id,
        }

    def _fetch_transcript(self, video_id: str) -> list[dict]:
        """
        Try to get an English transcript (manual or auto-generated).
        Falls back to the first available language.
        """
        try:
            # Version 1.x uses an API instance and its InnerTube client. The
            # old 0.6.x client scraped the watch page and parsed XML, which
            # often fails when YouTube returns an empty or changed response.
            transcript_list = YouTubeTranscriptApi().list(video_id)
            # Prefer manual English, then auto English, then anything
            try:
                t = transcript_list.find_manually_created_transcript(["en", "en-US", "en-GB"])
            except Exception:
                try:
                    t = transcript_list.find_generated_transcript(["en", "en-US", "en-GB"])
                except Exception:
                    # Last resort: use first available language
                    t = next(iter(transcript_list))
                    logger.warning(f"Using non-English transcript: {t.language}")

            data = t.fetch().to_raw_data()
            if not data:
                raise ValueError("Transcript is empty.")
            logger.info(f"Fetched {len(data)} segments for video {video_id}")
            return data

        except TranscriptsDisabled:
            raise ValueError(
                "Transcripts are disabled for this video. "
                "Please try a different video."
            )
        except NoTranscriptFound:
            raise ValueError(
                "No transcript found for this video. "
                "The video may not have captions."
            )
        except Exception as e:
            raise RuntimeError(f"Failed to fetch transcript: {str(e)}")

    # ─── Q&A ──────────────────────────────────────────────────────────────────

    def answer(
        self,
        query: str,
        alpha: float = 0.5,
        top_k: int = 3,
    ) -> dict:
        """
        Retrieve context and generate an answer.

        Returns:
            {
              'answer':     str,
              'chunks':     list[dict],   # retrieved chunks with scores
              'timestamps': list[dict],   # [{label, seconds, url}]
            }
        """
        if self.retriever is None:
            raise RuntimeError("No video loaded. Call load_video() first.")

        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty.")

        # ── Retrieve ──────────────────────────────────────────────────────────
        chunks = self.retriever.retrieve(query, top_k=top_k, alpha=alpha)

        if not chunks:
            return {
                "answer": "I couldn't find relevant information in the video transcript.",
                "chunks": [],
                "timestamps": [],
            }

        # ── Build context ─────────────────────────────────────────────────────
        context_parts = []
        for i, c in enumerate(chunks, 1):
            ts = seconds_to_mmss(c["start"])
            context_parts.append(f"[{ts}] {c['text']}")

        context = "\n\n".join(context_parts)

        # ── Prompt ────────────────────────────────────────────────────────────
        prompt = (
            "You are a helpful assistant answering questions about a YouTube video. "
            "Use ONLY the provided transcript excerpts to answer. "
            "If the answer is not in the excerpts, say 'The video does not cover this topic.'\n\n"
            f"Transcript excerpts:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        # Keep the prompt compact for faster CPU inference.
        prompt = self._truncate_prompt(prompt, max_chars=2600)

        # ── Generate ──────────────────────────────────────────────────────────
        tokenizer, model = get_generator()
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=384,
        )
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        output = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        answer = self._clean_answer(output)

        # ── Timestamps ───────────────────────────────────────────────────────
        timestamps = []
        seen = set()
        for c in chunks:
            sec = int(c["start"])
            if sec not in seen:
                seen.add(sec)
                timestamps.append({
                    "seconds": sec,
                    "label": seconds_to_mmss(c["start"]),
                    "url": f"https://www.youtube.com/watch?v={self.video_id}&t={sec}",
                })

        logger.info(f"Answer: {answer[:80]}…")
        return {
            "answer": answer,
            "chunks": chunks,
            "timestamps": timestamps,
        }

    # ─── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _truncate_prompt(prompt: str, max_chars: int) -> str:
        """Truncate prompt to max_chars, keeping the question at the end."""
        if len(prompt) <= max_chars:
            return prompt
        # Keep first line (instruction) + last 200 chars (question)
        lines = prompt.split("\n")
        head = lines[0]
        tail = "\n".join(lines[-4:])  # keep question block
        budget = max_chars - len(head) - len(tail) - 20
        truncated_context = prompt[len(head): len(head) + max(0, budget)]
        return head + truncated_context + "…\n\n" + tail

    @staticmethod
    def _clean_answer(text: str) -> str:
        """Post-process model output."""
        text = text.strip()
        # Remove common prefixes the model might repeat
        for prefix in ("Answer:", "A:", "Response:"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        # Capitalise first letter
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        # Ensure it ends with punctuation
        if text and text[-1] not in ".!?":
            text += "."
        return text
