"""Text preprocessing helpers for classifier models."""

from __future__ import annotations

import re
from html import unescape


def clean_text(text: str) -> str:
    """Normalize text for models that expect cleaned input (Fakespot)."""
    text = _clean_markdown(text)
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    text = text.replace("\r", " ")
    text = text.replace(" ,", ",")
    text = re.sub(r" +", " ", text)
    return text.strip()


def _clean_markdown(md_text: str) -> str:
    md_text = re.sub(r"```.*?```", "", md_text, flags=re.DOTALL)
    md_text = re.sub(r"`[^`]*`", "", md_text)
    md_text = re.sub(r"!\[.*?\]\(.*?\)", "", md_text)
    md_text = re.sub(r"\[([^\]]+)\]\(.*?\)", r"\1", md_text)
    md_text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", md_text)
    md_text = re.sub(r"(\*|_)(.*?)\1", r"\2", md_text)
    md_text = re.sub(r"#+ ", "", md_text)
    md_text = re.sub(r"^>.*$", "", md_text, flags=re.MULTILINE)
    md_text = re.sub(r"^(\s*[-*+]|\d+\.)\s+", "", md_text, flags=re.MULTILINE)
    md_text = re.sub(r"^\s*[-*_]{3,}\s*$", "", md_text, flags=re.MULTILINE)
    md_text = re.sub(r"\|.*?\|", "", md_text)
    md_text = re.sub(r"<.*?>", "", md_text)
    return unescape(md_text)
