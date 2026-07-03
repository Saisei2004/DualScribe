from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .config import Settings
from .models import SpeakerProfile, Utterance


LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _public_id(index: int) -> str:
    label = LABELS[index] if index < len(LABELS) else str(index + 1)
    return f"SPEAKER_{label}"


def _label_from_id(speaker_id: str) -> str:
    if speaker_id.startswith("SPEAKER_"):
        return speaker_id.removeprefix("SPEAKER_")
    return speaker_id


def normalize_speaker_id(
    raw: str | None,
    mapping: dict[str, str],
    max_speakers: int = 8,
    used_ids: set[str] | None = None,
) -> str:
    def claim(public_id: str) -> str:
        if used_ids is not None:
            used_ids.add(public_id)
        return public_id

    value = (raw or "").strip()
    if not value:
        value = "UNKNOWN"
    normalized = value.upper().replace(" ", "_").replace("-", "_")
    if normalized.startswith("SPEAKER_"):
        suffix = normalized.removeprefix("SPEAKER_")
        if suffix in LABELS:
            index = LABELS.index(suffix)
            if index < max_speakers:
                return claim(f"SPEAKER_{suffix}")
        if suffix.isdigit():
            index = max(0, int(suffix) - 1)
            if index < max_speakers:
                return claim(_public_id(index))
    if normalized in LABELS:
        index = LABELS.index(normalized)
        if index < max_speakers:
            return claim(_public_id(index))
    if normalized.isdigit():
        index = max(0, int(normalized) - 1)
        if index < max_speakers:
            return claim(_public_id(index))
    if value not in mapping:
        for index in range(max_speakers):
            candidate = _public_id(index)
            if used_ids is None or candidate not in used_ids:
                mapping[value] = candidate
                break
        else:
            mapping[value] = _public_id(max_speakers - 1)
    return claim(mapping[value])


def speaker_profiles_for_utterances(utterances: list[Utterance], max_speakers: int = 8) -> dict[str, SpeakerProfile]:
    profiles: dict[str, SpeakerProfile] = {}
    for utt in utterances:
        if not utt.speaker_id:
            utt.speaker_id = "SPEAKER_A"
        if utt.speaker_id not in profiles:
            label = _label_from_id(utt.speaker_id)
            profiles[utt.speaker_id] = SpeakerProfile(id=utt.speaker_id, label=label, name=label)
        if len(profiles) >= max_speakers:
            break
    if not profiles:
        profiles["SPEAKER_A"] = SpeakerProfile(id="SPEAKER_A", label="A", name="A")
    return profiles


class DiarizationService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._pipeline = None

    def _huggingface_token(self) -> str | None:
        if self.settings.huggingface_token:
            return self.settings.huggingface_token
        try:
            proc = subprocess.run(
                ["security", "find-generic-password", "-a", os.environ.get("USER", ""), "-s", "huggingface", "-w"],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return None
        token = (proc.stdout or "").strip()
        return token or None

    def has_huggingface_token(self) -> bool:
        return bool(self._huggingface_token())

    def _audio_input(self, wav_path: Path):
        import numpy as np
        import soundfile as sf
        import torch

        samples, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if samples.shape[1] > 1:
            samples = np.mean(samples, axis=1, keepdims=True)
        waveform = torch.from_numpy(samples.T.copy())
        return {"waveform": waveform, "sample_rate": int(sample_rate)}

    def diarize(self, wav_path: Path) -> list[tuple[float, float, str]]:
        if not self.settings.enable_pyannote:
            return []
        token = self._huggingface_token()
        if not token:
            return []
        try:
            os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
            from pyannote.audio import Pipeline
        except Exception:
            return []
        if self._pipeline is None:
            self._pipeline = Pipeline.from_pretrained(self.settings.pyannote_model, token=token)
        if self._pipeline is None:
            return []
        kwargs = {
            "min_speakers": max(1, self.settings.diarization_min_speakers),
            "max_speakers": max(1, self.settings.diarization_max_speakers),
        }
        try:
            output = self._pipeline(self._audio_input(wav_path), **kwargs)
        except TypeError:
            output = self._pipeline(self._audio_input(wav_path))
        diarization = getattr(output, "exclusive_speaker_diarization", None) or output
        segments: list[tuple[float, float, str]] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append((float(turn.start), float(turn.end), str(speaker)))
        return segments

    def assign_speakers(self, utterances: list[Utterance], diarization: list[tuple[float, float, str]]) -> tuple[list[Utterance], dict[str, SpeakerProfile]]:
        if not diarization:
            mapping: dict[str, str] = {}
            used_ids: set[str] = set()
            for utt in utterances:
                utt.speaker_id = normalize_speaker_id(
                    utt.speaker_id,
                    mapping,
                    self.settings.max_speakers,
                    used_ids,
                )
            return utterances, speaker_profiles_for_utterances(utterances, self.settings.max_speakers)

        raw_to_public: dict[str, str] = {}
        speakers: dict[str, SpeakerProfile] = {}

        for utt in utterances:
            overlap_by_speaker: dict[str, float] = {}
            for start, end, raw_speaker in diarization:
                overlap = max(0.0, min(utt.end, end) - max(utt.start, start))
                if overlap > 0:
                    overlap_by_speaker[raw_speaker] = overlap_by_speaker.get(raw_speaker, 0.0) + overlap
            if overlap_by_speaker:
                raw = max(overlap_by_speaker.items(), key=lambda item: item[1])[0]
            else:
                raw = "UNKNOWN"
            if raw not in raw_to_public:
                index = len(raw_to_public)
                if index >= self.settings.max_speakers:
                    raw_to_public[raw] = _public_id(self.settings.max_speakers - 1)
                    utt.speaker_id = raw_to_public[raw]
                    continue
                public_id = _public_id(index)
                raw_to_public[raw] = public_id
                label = _label_from_id(public_id)
                speakers[public_id] = SpeakerProfile(id=public_id, label=label, name=label)
            utt.speaker_id = raw_to_public[raw]

        return utterances, speakers
