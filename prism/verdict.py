"""Shared verdict helpers for detector responses."""

from __future__ import annotations

import os
from typing import Any


def _threshold(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def classifier_verdict(ai_score: float) -> dict[str, str]:
    """Map a 0-1 AI score to a soft, signal-based verdict."""
    strong_ai = _threshold("PRISM_STRONG_AI_THRESHOLD", "0.75")
    lean_ai = _threshold("PRISM_LEAN_AI_THRESHOLD", "0.55")
    lean_human = _threshold("PRISM_LEAN_HUMAN_THRESHOLD", "0.45")
    strong_human = _threshold("PRISM_STRONG_HUMAN_THRESHOLD", "0.25")

    if ai_score >= strong_ai:
        return {
            "verdict": "Strong signal: AI-generated",
            "signal_strength": "strong_ai",
        }
    if ai_score >= lean_ai:
        return {
            "verdict": "Leans AI-generated",
            "signal_strength": "lean_ai",
        }
    if ai_score <= strong_human:
        return {
            "verdict": "Strong signal: Human-written",
            "signal_strength": "strong_human",
        }
    if ai_score <= lean_human:
        return {
            "verdict": "Leans human-written",
            "signal_strength": "lean_human",
        }
    return {
        "verdict": "Uncertain — mixed signals",
        "signal_strength": "uncertain",
    }


def classifier_confidence_note(
    ai_score: float,
    chunk_count: int,
    score_spread: float | None = None,
) -> str:
    """Build a human-readable note for classifier results."""
    ai_percent = round(ai_score * 100, 1)
    note = (
        f"Estimated {ai_percent}% AI-generated. "
        "This is a statistical signal, not proof of authorship."
    )
    if chunk_count > 1:
        note += f" Score averaged across {chunk_count} text chunks."
    if score_spread is not None and score_spread >= 0.25:
        note += " Chunk scores varied widely — treat this result cautiously."
    return note


def heuristic_verdict(
    avg_perplexity: float,
    burstiness: float,
    perplexity_threshold: float,
    burstiness_threshold: float,
) -> dict[str, Any]:
    """Return a soft heuristic verdict with explanatory signals."""
    low_perplexity = avg_perplexity < perplexity_threshold
    low_burstiness = burstiness < burstiness_threshold

    if low_perplexity and low_burstiness:
        return {
            "verdict": "Leans AI-generated",
            "signal_strength": "lean_ai",
            "confidence_note": (
                "Both average perplexity and burstiness are below thresholds, "
                "which can indicate AI-like uniformity. Heuristic only."
            ),
        }

    if low_perplexity and not low_burstiness:
        return {
            "verdict": "Uncertain — mixed signals",
            "signal_strength": "uncertain",
            "confidence_note": (
                "Perplexity is low, but burstiness is high — common in polished "
                "professional writing from both humans and AI. Heuristic only."
            ),
        }

    if not low_perplexity and low_burstiness:
        return {
            "verdict": "Leans human-written",
            "signal_strength": "lean_human",
            "confidence_note": (
                "Burstiness is low but perplexity is not — weak AI signal. "
                "Heuristic only."
            ),
        }

    return {
        "verdict": "Leans human-written",
        "signal_strength": "lean_human",
        "confidence_note": (
            "Perplexity and burstiness do not match typical AI patterns. "
            "Heuristic only."
        ),
    }
