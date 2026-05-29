"""Split long text into model-sized chunks."""

from __future__ import annotations

import nltk


def iter_text_chunks(text: str, tokenizer, max_tokens: int) -> list[str]:
    """Return text chunks that fit within the model token limit."""
    effective_max = max(32, max_tokens - 2)
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    if len(token_ids) <= effective_max:
        return [text]

    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= 1:
        return _sliding_window_chunks(token_ids, tokenizer, effective_max)

    chunks: list[str] = []
    current_sentences: list[str] = []
    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        sentence_length = len(tokenizer.encode(sentence, add_special_tokens=False))
        if sentence_length > effective_max:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_length = 0
            sentence_ids = tokenizer.encode(sentence, add_special_tokens=False)
            chunks.extend(_sliding_window_chunks(sentence_ids, tokenizer, effective_max))
            continue

        if current_sentences and current_length + sentence_length > effective_max:
            chunks.append(" ".join(current_sentences))
            current_sentences = [sentence]
            current_length = sentence_length
        else:
            current_sentences.append(sentence)
            current_length += sentence_length

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return [chunk for chunk in chunks if chunk.strip()]


def _sliding_window_chunks(
    token_ids: list[int],
    tokenizer,
    effective_max: int,
) -> list[str]:
    stride = max(effective_max // 2, 1)
    chunks: list[str] = []
    for start in range(0, len(token_ids), stride):
        window = token_ids[start : start + effective_max]
        if not window:
            continue
        chunk = tokenizer.decode(window, skip_special_tokens=True).strip()
        if chunk:
            chunks.append(chunk)
        if start + effective_max >= len(token_ids):
            break
    return chunks
