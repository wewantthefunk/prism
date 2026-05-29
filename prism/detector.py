"""Core AI text detection using GPT-2 perplexity and burstiness heuristics."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any

import nltk
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from prism.verdict import heuristic_verdict

logger = logging.getLogger(__name__)

DETECTOR_CHOICES: dict[str, str] = {
    "fakespot": "RoBERTa (Fakespot v1)",
    "deberta": "DeBERTa (Desklib v1)",
    "roberta": "RoBERTa (HC3 / ChatGPT)",
    "heuristic": "GPT-2 Heuristic",
}

CLASSIFIER_DETECTORS = {"roberta", "fakespot", "deberta"}
DEFAULT_DETECTOR = "fakespot"

_checker_instances: dict[str, object] = {}
_checker_lock = threading.Lock()


def get_detector_choices() -> dict[str, str]:
    """Return available detector ids mapped to display labels."""
    return dict(DETECTOR_CHOICES)


def get_checker(detector: str | None = None):
    """Return a process-wide singleton for the requested detector."""
    detector_id = (detector or DEFAULT_DETECTOR).strip().lower()
    if detector_id not in DETECTOR_CHOICES:
        raise ValueError(
            f"Unknown detector: {detector_id}. "
            f"Choose one of: {', '.join(DETECTOR_CHOICES)}."
        )

    if detector_id not in _checker_instances:
        with _checker_lock:
            if detector_id not in _checker_instances:
                if detector_id == "heuristic":
                    _checker_instances[detector_id] = SimpleAIChecker()
                elif detector_id in CLASSIFIER_DETECTORS:
                    from prism.classifier_detector import build_classifier_checker

                    _checker_instances[detector_id] = build_classifier_checker(detector_id)
    return _checker_instances[detector_id]


def preload_detectors() -> None:
    """Load configured detectors into memory."""
    preload_list = os.getenv(
        "PRISM_PRELOAD_DETECTORS",
        "heuristic,fakespot",
    )
    for detector_id in preload_list.split(","):
        detector_id = detector_id.strip().lower()
        if detector_id in DETECTOR_CHOICES:
            get_checker(detector_id)


class SimpleAIChecker:
    """Detect likely AI-generated text via sentence-level perplexity statistics."""

    def __init__(
        self,
        model_name: str | None = None,
        perplexity_threshold: float | None = None,
        burstiness_threshold: float | None = None,
        min_sentence_length: int | None = None,
        max_text_length: int | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("PRISM_MODEL_NAME", "gpt2")
        self.perplexity_threshold = float(
            perplexity_threshold
            if perplexity_threshold is not None
            else os.getenv("PRISM_PERPLEXITY_THRESHOLD", "80")
        )
        self.burstiness_threshold = float(
            burstiness_threshold
            if burstiness_threshold is not None
            else os.getenv("PRISM_BURSTINESS_THRESHOLD", "40")
        )
        self.min_sentence_length = int(
            min_sentence_length
            if min_sentence_length is not None
            else os.getenv("PRISM_MIN_SENTENCE_LENGTH", "5")
        )
        self.max_text_length = int(
            max_text_length
            if max_text_length is not None
            else os.getenv("PRISM_MAX_TEXT_LENGTH", "50000")
        )

        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

        logger.info("Loading GPT-2 model: %s", self.model_name)
        self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_name)
        self.model = GPT2LMHeadModel.from_pretrained(self.model_name)
        self.model.eval()
        logger.info("Model loaded successfully")

    def calculate_sentence_perplexity(self, sentence: str) -> float | None:
        """Calculate the perplexity of a single sentence."""
        encodings = self.tokenizer(sentence, return_tensors="pt")
        input_ids = encodings.input_ids

        if input_ids.shape[1] <= 1:
            return None

        with torch.no_grad():
            outputs = self.model(input_ids, labels=input_ids)
            loss = outputs.loss
            perplexity = math.exp(loss.item())

        return perplexity

    def analyze_text(self, text: str) -> dict[str, Any]:
        """Analyze text for average perplexity, burstiness, and a heuristic verdict."""
        if not text or not text.strip():
            return {"error": "Text is empty."}

        if len(text) > self.max_text_length:
            return {
                "error": (
                    f"Text exceeds maximum length of {self.max_text_length} characters."
                )
            }

        sentences = nltk.sent_tokenize(text)
        sentences = [
            s.strip()
            for s in sentences
            if len(s.strip()) > self.min_sentence_length
        ]

        if not sentences:
            return {"error": "Text is too short to analyze."}

        perplexities: list[float] = []
        for sentence in sentences:
            perp = self.calculate_sentence_perplexity(sentence)
            if perp is not None:
                perplexities.append(perp)

        if not perplexities:
            return {"error": "Could not calculate perplexity for this text."}

        avg_perplexity = float(np.mean(perplexities))
        burstiness = float(np.std(perplexities))
        verdict_info = heuristic_verdict(
            avg_perplexity,
            burstiness,
            self.perplexity_threshold,
            self.burstiness_threshold,
        )

        return {
            "detector": "heuristic",
            "avg_perplexity": round(avg_perplexity, 2),
            "burstiness": round(burstiness, 2),
            "sentence_count": len(sentences),
            "verdict": verdict_info["verdict"],
            "signal_strength": verdict_info["signal_strength"],
            "confidence_note": verdict_info["confidence_note"],
        }
