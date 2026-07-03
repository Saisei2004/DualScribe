from __future__ import annotations

import queue
import threading
import time
import wave
from pathlib import Path
from typing import Callable, Iterable

from .config import Settings
from .models import WordStamp


DEFAULT_MEDICAL_HINTS = [
    "SpO2",
    "サチュレーション",
    "血圧",
    "脈拍",
    "体温",
    "酸素",
    "褥瘡",
    "疼痛",
    "腹水",
    "点滴",
    "フェントス",
    "ナルサス",
    "オキシコンチン",
    "在宅",
    "訪問診療",
    "退院支援",
]


class CloudSttUnavailable(RuntimeError):
    pass


class GoogleStreamingSttSession:
    """Threaded bridge from raw PCM chunks to GCP Speech-to-Text v2 streaming results."""

    def __init__(
        self,
        settings: Settings,
        on_result: Callable[[str, bool, float | None], None],
        on_error: Callable[[str], None],
    ):
        self.settings = settings
        self.on_result = on_result
        self.on_error = on_error
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=200)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._closed = False
        self._ended = threading.Event()
        self._started_at = time.monotonic()
        self._error: str | None = None

    def start(self) -> None:
        if not self.settings.enable_cloud_stt:
            raise CloudSttUnavailable("ENABLE_CLOUD_STT=false")
        self._thread.start()

    def write(self, pcm: bytes) -> None:
        if self._closed:
            return
        if self._ended.is_set():
            return
        try:
            self._queue.put_nowait(pcm)
        except queue.Full:
            # Realtime display is intentionally non-authoritative; drop rather than block recording.
            pass

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    def join(self, timeout: float = 3.0) -> None:
        self._thread.join(timeout=timeout)

    @property
    def ended(self) -> bool:
        return self._ended.is_set()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self._started_at

    @property
    def error(self) -> str | None:
        return self._error

    def _streaming_config(self):
        from google.cloud.speech_v2.types import cloud_speech

        recognition_config = cloud_speech.RecognitionConfig(
            explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
                encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=self.settings.sample_rate,
                audio_channel_count=1,
            ),
            language_codes=[self.settings.stt_language_code],
            model=self.settings.stt_model,
            features=cloud_speech.RecognitionFeatures(enable_automatic_punctuation=True),
        )
        if DEFAULT_MEDICAL_HINTS:
            phrase_set = cloud_speech.PhraseSet(
                phrases=[cloud_speech.PhraseSet.Phrase(value=phrase) for phrase in DEFAULT_MEDICAL_HINTS],
                boost=self.settings.stt_adaptation_boost,
            )
            recognition_config.adaptation = cloud_speech.SpeechAdaptation(
                phrase_sets=[cloud_speech.SpeechAdaptation.AdaptationPhraseSet(inline_phrase_set=phrase_set)]
            )
        return cloud_speech.StreamingRecognitionConfig(
            config=recognition_config,
            streaming_features=cloud_speech.StreamingRecognitionFeatures(interim_results=True),
        )

    def _recognizer_name(self) -> str:
        recognizer = self.settings.stt_recognizer or "_"
        if recognizer.startswith("projects/"):
            return recognizer
        return (
            f"projects/{self.settings.google_cloud_project}/"
            f"locations/{self.settings.stt_location}/recognizers/{recognizer}"
        )

    def _request_iter(self):
        from google.cloud.speech_v2.types import cloud_speech

        yield cloud_speech.StreamingRecognizeRequest(
            recognizer=self._recognizer_name(),
            streaming_config=self._streaming_config(),
        )
        got_audio = False
        keepalive = b"\x00" * int(self.settings.sample_rate * 2 * 0.1)
        while True:
            try:
                chunk = self._queue.get(timeout=0.5 if got_audio else 2.0)
            except queue.Empty:
                if self._closed:
                    break
                if not got_audio:
                    continue
                chunk = keepalive
            if chunk is None:
                break
            got_audio = True
            for start in range(0, len(chunk), 15_000):
                yield cloud_speech.StreamingRecognizeRequest(audio=chunk[start : start + 15_000])

    def _run(self) -> None:
        try:
            from google.api_core.client_options import ClientOptions
            from google.cloud import speech_v2

            if self.settings.stt_location == "global":
                client = speech_v2.SpeechClient()
            else:
                client = speech_v2.SpeechClient(
                    client_options=ClientOptions(api_endpoint=f"{self.settings.stt_location}-speech.googleapis.com")
                )
            responses = client.streaming_recognize(requests=self._request_iter())
            for response in responses:
                for result in response.results:
                    if not result.alternatives:
                        continue
                    text = result.alternatives[0].transcript.strip()
                    if text:
                        stability = float(result.stability) if result.stability else None
                        self.on_result(text, bool(result.is_final), stability)
        except Exception as exc:
            self._error = str(exc)
            if not self._closed:
                self.on_error(str(exc))
        finally:
            self._ended.set()


class BatchSttService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def transcribe_wav_streaming(self, wav_path: Path, base_offset: float = 0.0) -> list[WordStamp]:
        if not self.settings.enable_cloud_stt:
            return []
        try:
            from google.cloud import speech
        except Exception:
            return []

        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            audio = wf.readframes(wf.getnframes())

        client = speech.SpeechClient()
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=sample_rate,
            language_code=self.settings.stt_language_code,
            enable_automatic_punctuation=True,
            enable_word_time_offsets=True,
        )
        streaming_config = speech.StreamingRecognitionConfig(config=config, interim_results=False)

        def requests() -> Iterable:
            chunk_size = int(sample_rate * 2 * 0.1)
            for i in range(0, len(audio), chunk_size):
                yield speech.StreamingRecognizeRequest(audio_content=audio[i : i + chunk_size])

        words: list[WordStamp] = []
        try:
            for response in client.streaming_recognize(config=streaming_config, requests=requests()):
                for result in response.results:
                    if not result.is_final or not result.alternatives:
                        continue
                    for word in result.alternatives[0].words:
                        start = word.start_time.total_seconds() + base_offset
                        end = word.end_time.total_seconds() + base_offset
                        words.append(
                            WordStamp(
                                text=word.word,
                                start=start,
                                end=end,
                                confidence=getattr(word, "confidence", None) or None,
                            )
                        )
        except Exception:
            return []
        return words
