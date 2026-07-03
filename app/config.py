from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_cloud_project: str = "nakazawa-laborary"
    google_cloud_location: str = "global"
    gemini_model: str = "gemini-2.5-pro"
    gemini_review_model: str = "gemini-2.5-flash"
    gemini_thinking_budget: int = 512
    gemini_frequency_penalty: float = 0.3

    enable_cloud_stt: bool = True
    stt_language_code: str = "ja-JP"
    stt_location: str = "global"
    stt_recognizer: str = "_"
    stt_model: str = "latest_long"
    stt_adaptation_boost: float = 10.0
    stt_stream_rotation_seconds: int = 240
    stt_stream_reconnect_backoff_seconds: float = 1.5

    max_speakers: int = 8
    diarization_min_speakers: int = 1
    diarization_max_speakers: int = 8

    enable_audio_preprocessing: bool = True
    enable_light_denoise: bool = True
    enable_vad_trim: bool = True

    enable_pyannote: bool = False
    huggingface_token: str | None = None
    pyannote_model: str = "pyannote/speaker-diarization-community-1"

    allow_mock_gemini: bool = False

    chunk_seconds: int = 300
    overlap_seconds: int = 15
    chunk_concurrency: int = 2
    sample_rate: int = 16000

    sessions_dir: Path = Path("work/sessions")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.sessions_dir.mkdir(parents=True, exist_ok=True)
    return settings
