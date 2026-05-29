"""Transformer-based AI text classifiers with chunked scoring."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import nltk
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from prism.chunking import iter_text_chunks
from prism.desklib_model import DesklibAIDetectionModel
from prism.text_utils import clean_text
from prism.verdict import classifier_confidence_note, classifier_verdict

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClassifierConfig:
    detector_id: str
    model_name: str
    max_tokens: int
    preprocess: Callable[[str], str] | None = None
    backend: str = "sequence_classification"


class TransformerAIChecker:
    """Score text with a transformer classifier, aggregating chunked results."""

    def __init__(self, config: ClassifierConfig) -> None:
        self.detector_id = config.detector_id
        self.model_name = config.model_name
        self.max_tokens = config.max_tokens
        self.preprocess = config.preprocess
        self.backend = config.backend
        self.max_text_length = int(os.getenv("PRISM_MAX_TEXT_LENGTH", "50000"))
        self.min_text_length = int(os.getenv("PRISM_CLASSIFIER_MIN_CHARS", "20"))

        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

        logger.info("Loading classifier model (%s): %s", self.detector_id, self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.backend == "desklib":
            self.model = DesklibAIDetectionModel.from_pretrained(self.model_name)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval()
        self._human_label_ids = self._resolve_human_label_ids()
        logger.info("Classifier loaded successfully: %s", self.detector_id)

    def _resolve_human_label_ids(self) -> set[int]:
        if self.backend == "desklib":
            return set()

        id2label = self.model.config.id2label or {}
        human_ids: set[int] = set()
        for label_id, label in id2label.items():
            if "human" in label.lower():
                human_ids.add(int(label_id))
        if not human_ids and id2label:
            human_ids = {0}
        return human_ids

    def _prepare_text(self, text: str) -> str:
        prepared = text.strip()
        if self.preprocess is not None:
            prepared = self.preprocess(prepared)
        return prepared

    def _score_chunk(self, chunk: str) -> float:
        inputs = self.tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
        )

        with torch.no_grad():
            if self.backend == "desklib":
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
                return float(torch.sigmoid(outputs["logits"]).item())

            outputs = self.model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]
            human_score = sum(
                float(probabilities[label_id]) for label_id in self._human_label_ids
            )
            return 1.0 - human_score

    def analyze_text(self, text: str) -> dict[str, Any]:
        """Return aggregated classifier scores and a soft verdict."""
        if not text or not text.strip():
            return {"error": "Text is empty."}

        if len(text) > self.max_text_length:
            return {
                "error": (
                    f"Text exceeds maximum length of {self.max_text_length} characters."
                )
            }

        prepared = self._prepare_text(text)
        if len(prepared) < self.min_text_length:
            return {"error": "Text is too short to analyze."}

        chunks = iter_text_chunks(prepared, self.tokenizer, self.max_tokens)
        if not chunks:
            return {"error": "Text is too short to analyze."}

        chunk_scores = [self._score_chunk(chunk) for chunk in chunks]
        ai_score = sum(chunk_scores) / len(chunk_scores)
        max_ai_score = max(chunk_scores)
        min_ai_score = min(chunk_scores)
        score_spread = max_ai_score - min_ai_score
        human_score = 1.0 - ai_score
        verdict_info = classifier_verdict(ai_score)

        result: dict[str, Any] = {
            "detector": self.detector_id,
            "verdict": verdict_info["verdict"],
            "signal_strength": verdict_info["signal_strength"],
            "ai_score": round(ai_score, 4),
            "human_score": round(human_score, 4),
            "ai_score_percent": round(ai_score * 100, 1),
            "chunk_count": len(chunks),
            "chunk_scores": [round(score, 4) for score in chunk_scores],
            "max_ai_score": round(max_ai_score, 4),
            "min_ai_score": round(min_ai_score, 4),
            "confidence_note": classifier_confidence_note(
                ai_score,
                len(chunks),
                score_spread if len(chunks) > 1 else None,
            ),
        }

        if self.backend != "desklib":
            label = "AI" if ai_score >= 0.5 else "Human"
            id2label = self.model.config.id2label or {}
            for label_id, label_name in id2label.items():
                if label.lower() in label_name.lower():
                    label = label_name
                    break
            result["label"] = label

        return result


def build_classifier_checker(detector_id: str) -> TransformerAIChecker:
    """Construct a configured classifier instance."""
    configs = {
        "roberta": ClassifierConfig(
            detector_id="roberta",
            model_name=os.getenv(
                "PRISM_ROBERTA_MODEL",
                "Hello-SimpleAI/chatgpt-detector-roberta",
            ),
            max_tokens=int(os.getenv("PRISM_ROBERTA_MAX_TOKENS", "512")),
        ),
        "fakespot": ClassifierConfig(
            detector_id="fakespot",
            model_name=os.getenv(
                "PRISM_FAKESPOT_MODEL",
                "fakespot-ai/roberta-base-ai-text-detection-v1",
            ),
            max_tokens=int(os.getenv("PRISM_FAKESPOT_MAX_TOKENS", "512")),
            preprocess=clean_text,
        ),
        "deberta": ClassifierConfig(
            detector_id="deberta",
            model_name=os.getenv(
                "PRISM_DEBERTA_MODEL",
                "desklib/ai-text-detector-v1.01",
            ),
            max_tokens=int(os.getenv("PRISM_DEBERTA_MAX_TOKENS", "768")),
            backend="desklib",
        ),
    }
    if detector_id not in configs:
        raise ValueError(f"Unknown classifier detector: {detector_id}")
    return TransformerAIChecker(configs[detector_id])
