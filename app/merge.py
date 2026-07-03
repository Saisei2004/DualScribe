from __future__ import annotations

from .models import Utterance
from .text_alignment import kana_similarity


def _boundary_score(utt: Utterance, chunk_start: float, chunk_end: float) -> float:
    mid = (utt.start + utt.end) / 2
    return min(abs(mid - chunk_start), abs(chunk_end - mid))


def _required_similarity(candidate: Utterance, old: Utterance) -> float:
    """Short backchannels (うん/はい) repeat legitimately, so demand near-exact
    matches plus strong time overlap before treating them as duplicates."""
    shorter = min(len(candidate.text), len(old.text))
    if shorter <= 4:
        return 0.85
    if shorter <= 10:
        return 0.7
    return 0.55


def merge_chunk_utterances(
    existing: list[Utterance],
    incoming: list[Utterance],
    chunk_start: float,
    chunk_end: float,
    overlap_seconds: int,
    chunk_seconds: int = 300,
) -> list[Utterance]:
    if not existing:
        return sorted(incoming, key=lambda u: (u.start, u.end))
    merged = list(existing)
    overlap_start = max(0.0, chunk_start)
    overlap_end = chunk_start + overlap_seconds + 2
    for candidate in incoming:
        duplicate_index: int | None = None
        duplicate_score = 0.0
        duplicate_required = 1.0
        if candidate.start <= overlap_end:
            for i, old in enumerate(merged[-20:]):
                real_i = len(merged) - min(20, len(merged)) + i
                time_overlap = max(0.0, min(old.end, candidate.end) - max(old.start, candidate.start))
                gap = max(old.start, candidate.start) - min(old.end, candidate.end)
                if time_overlap <= 0 and gap > 3.0:
                    continue
                required = _required_similarity(candidate, old)
                if required >= 0.85:
                    shortest = max(0.2, min(old.end - old.start, candidate.end - candidate.start))
                    if time_overlap / shortest < 0.5:
                        continue
                sim = kana_similarity(old.text, candidate.text)
                if sim > duplicate_score:
                    duplicate_score = sim
                    duplicate_index = real_i
                    duplicate_required = required
        if duplicate_index is not None and duplicate_score >= duplicate_required:
            old = merged[duplicate_index]
            old_chunk_start = max(0.0, (old.chunk_index or 0) * (chunk_seconds - overlap_seconds))
            old_chunk_end = old_chunk_start + chunk_seconds
            if _boundary_score(candidate, chunk_start, chunk_end) >= _boundary_score(old, old_chunk_start, old_chunk_end):
                merged[duplicate_index] = candidate
            continue
        if candidate.end >= overlap_start:
            merged.append(candidate)
    return sorted(merged, key=lambda u: (u.start, u.end, u.id))
