from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .models import Utterance, WordStamp

try:
    from janome.tokenizer import Tokenizer
except Exception:  # pragma: no cover - optional import guard
    Tokenizer = None  # type: ignore[assignment]


_tokenizer = Tokenizer() if Tokenizer else None

_PUNCT_RE = re.compile(r"[\s、。，．,.!?！？「」『』（）()\[\]…・:：;；~〜ー*※-]+")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _hiragana_to_katakana(text: str) -> str:
    return "".join(
        chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch
        for ch in text
    )


def to_kana(text: str) -> str:
    """Convert text to a normalized katakana/ascii string for robust matching.

    Uses Janome readings when available so that kanji from Gemini and kana or
    different kanji variants from Cloud STT map to the same representation.
    Punctuation and whitespace are dropped because the two systems disagree on
    them constantly.
    """
    stripped = _PUNCT_RE.sub("", text or "")
    if not stripped:
        return ""
    if _tokenizer:
        parts: list[str] = []
        for token in _tokenizer.tokenize(stripped):
            reading = getattr(token, "reading", "*")
            if reading and reading != "*":
                parts.append(reading)
            else:
                parts.append(_hiragana_to_katakana(token.surface))
        return "".join(parts).lower()
    return _hiragana_to_katakana(stripped).lower()


def tokenize(text: str) -> list[str]:
    if _tokenizer:
        tokens = [token.surface for token in _tokenizer.tokenize(text) if token.surface.strip()]
        if tokens:
            return tokens
    return [ch for ch in normalize_text(text) if ch.strip()]


@dataclass
class _TimedChar:
    start: float
    end: float


def _timed_kana_from_words(words: list[WordStamp]) -> tuple[str, list[_TimedChar]]:
    """Kana string of the whole STT output plus per-character time spans."""
    chars: list[str] = []
    times: list[_TimedChar] = []
    for word in words:
        kana = to_kana(word.text)
        if not kana:
            continue
        span = max(0.01, word.end - word.start)
        unit = span / len(kana)
        for i, ch in enumerate(kana):
            chars.append(ch)
            times.append(_TimedChar(word.start + unit * i, word.start + unit * (i + 1)))
    return "".join(chars), times


def align_utterances_to_stt(
    utterances: list[Utterance],
    words: list[WordStamp],
    min_confidence: float = 0.35,
) -> list[Utterance]:
    """Globally align Gemini utterances to STT word timestamps.

    Both sides are normalized to kana so that spelling variants (kanji vs kana,
    表記揺れ) still match. A single SequenceMatcher pass over the concatenated
    chunk text yields monotonic matching blocks, which gives every utterance a
    time span plus an alignment confidence (= fraction of its characters that
    matched STT audio). Low-confidence utterances keep their Gemini-estimated
    times so the timeline never regresses to nonsense values.
    """
    if not utterances:
        return utterances
    stt_kana, stt_times = _timed_kana_from_words(sorted(words, key=lambda w: (w.start, w.end)))
    if not stt_kana:
        for utt in utterances:
            utt.align_confidence = 0.0
        return utterances

    ranges: list[tuple[int, int]] = []
    gemini_parts: list[str] = []
    cursor = 0
    for utt in utterances:
        kana = to_kana(utt.text)
        ranges.append((cursor, cursor + len(kana)))
        gemini_parts.append(kana)
        cursor += len(kana)
    gemini_kana = "".join(gemini_parts)
    if not gemini_kana:
        for utt in utterances:
            utt.align_confidence = 0.0
        return utterances

    matcher = difflib.SequenceMatcher(None, gemini_kana, stt_kana, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size > 0]

    last_end: float | None = None
    for utt, (a0, a1) in zip(utterances, ranges):
        length = a1 - a0
        if length <= 0:
            utt.align_confidence = 0.0
            continue
        matched = 0
        span_start: float | None = None
        span_end: float | None = None
        for block in blocks:
            overlap_start = max(a0, block.a)
            overlap_end = min(a1, block.a + block.size)
            if overlap_end <= overlap_start:
                continue
            matched += overlap_end - overlap_start
            b_from = block.b + (overlap_start - block.a)
            b_to = block.b + (overlap_end - block.a) - 1
            if 0 <= b_from < len(stt_times) and 0 <= b_to < len(stt_times):
                if span_start is None:
                    span_start = stt_times[b_from].start
                span_end = stt_times[b_to].end
        confidence = round(matched / length, 3)
        utt.align_confidence = confidence
        if span_start is not None and span_end is not None and span_end > span_start and confidence >= min_confidence:
            utt.start = span_start
            utt.end = span_end
        if last_end is not None and utt.start < last_end - 1.0:
            # keep the timeline loosely monotonic even when a low-confidence
            # utterance kept its Gemini estimate
            shift = last_end - utt.start
            if utt.align_confidence < min_confidence:
                utt.start += shift
                utt.end = max(utt.end + shift, utt.start + 0.2)
        last_end = max(last_end or 0.0, utt.end)
    return utterances


def text_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def kana_similarity(a: str, b: str) -> float:
    """Similarity on kana-normalized text: robust to 表記揺れ across systems."""
    ka, kb = to_kana(a), to_kana(b)
    if not ka or not kb:
        return text_similarity(a, b)
    return difflib.SequenceMatcher(None, ka, kb).ratio()


_REPEAT_UNIT_RE = re.compile(r"(.{1,6}?)\1{3,}", re.S)


def collapse_degenerate_repetition(text: str, keep: int = 3) -> tuple[str, bool]:
    """Deterministically collapse degenerate repetition loops (e.g. 「うん。」×300).

    Model-side decoding loops occasionally emit hundreds of copies of a short
    unit. Collapsing to `keep` copies is a pure-text last line of defense and
    never touches numbers (SpO2 99 99 ... could be legitimate readings).
    """
    if not text:
        return text, False

    collapsed = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal collapsed
        unit = match.group(1)
        if unit.strip().isdigit():
            return match.group(0)
        collapsed = True
        return unit * keep

    result = _REPEAT_UNIT_RE.sub(_sub, text)
    return result, collapsed
