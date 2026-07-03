from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WordStamp(BaseModel):
    text: str
    start: float
    end: float
    confidence: float | None = None


class ChunkState(BaseModel):
    index: int
    start: float
    end: float
    status: Literal["queued", "processing", "done", "error"] = "queued"
    error: str | None = None
    transcript: str = ""
    utterance_ids: list[str] = Field(default_factory=list)


class SpeakerProfile(BaseModel):
    id: str
    label: str
    name: str
    suggested_name: str | None = None
    editable: bool = True


class Utterance(BaseModel):
    id: str
    start: float
    end: float
    speaker_id: str = "SPEAKER_A"
    text: str
    source: Literal["gemini", "review"] = "gemini"
    final: bool = True
    chunk_index: int | None = None
    audio_url: str | None = None
    align_confidence: float | None = None


class SessionState(BaseModel):
    id: str
    mode: Literal["file", "live"]
    status: Literal["created", "recording", "processing", "done", "error"] = "created"
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
    source_path: str | None = None
    normalized_wav_path: str | None = None
    duration: float = 0
    chunks: list[ChunkState] = Field(default_factory=list)
    live_transcript: str = ""
    stt_words: list[WordStamp] = Field(default_factory=list)
    speakers: dict[str, SpeakerProfile] = Field(default_factory=dict)
    utterances: list[Utterance] = Field(default_factory=list)
    running_summary: str = ""
    final_summary: str = ""
    final_review_notes: str = ""
    logs: list[str] = Field(default_factory=list)
    recording_revision: int = 0

    def touch(self) -> None:
        self.updated_at = now_iso()

    def add_log(self, message: str) -> None:
        self.logs.append(f"{now_iso()} {message}")
        self.logs = self.logs[-300:]
        self.touch()

    @property
    def session_dir(self) -> Path:
        return Path("work/sessions") / self.id
