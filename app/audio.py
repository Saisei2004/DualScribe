from __future__ import annotations

import asyncio
import math
import subprocess
import wave
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Settings


def run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "ffmpeg failed").strip())


def _speech_filter(settings: "Settings | None", *, vad_trim: bool) -> str | None:
    if not settings or not settings.enable_audio_preprocessing:
        return None
    filters: list[str] = [
        "highpass=f=70",
    ]
    if settings.enable_light_denoise:
        filters.append("afftdn=nr=3:nf=-25")
    filters.append("loudnorm=I=-23:TP=-2:LRA=7")
    if vad_trim and settings.enable_vad_trim:
        # Keep this conservative: the normalized WAV is the timestamp authority.
        # FFmpeg stop-period trimming can remove everything after the first
        # silence in long meetings, so only strip tiny leading silence.
        filters.append("silenceremove=start_periods=1:start_silence=0.12:start_threshold=-55dB:detection=rms")
    return ",".join(filters)


def _append_filter(args: list[str], settings: "Settings | None", *, vad_trim: bool) -> list[str]:
    audio_filter = _speech_filter(settings, vad_trim=vad_trim)
    if audio_filter:
        args.extend(["-af", audio_filter])
    return args


def normalize_to_wav16(input_path: Path, output_path: Path, settings: "Settings | None" = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.stem + ".part.wav")
    args = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    _append_filter(args, settings, vad_trim=True)
    args.extend(["-c:a", "pcm_s16le", str(tmp_path)])
    run_ffmpeg(args)
    tmp_path.replace(output_path)


def pcm_to_wav16(
    pcm_path: Path,
    output_path: Path,
    sample_rate: int = 16000,
    settings: "Settings | None" = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.stem + ".part.wav")
    args = [
        "ffmpeg",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        str(pcm_path),
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    # No VAD trim here: live chunks, Gemini/STT timestamps and utterance clips
    # are all on the raw-PCM time axis, so the archived WAV must keep it too.
    _append_filter(args, settings, vad_trim=False)
    args.extend(["-c:a", "pcm_s16le", str(tmp_path)])
    run_ffmpeg(args)
    tmp_path.replace(output_path)


def extract_pcm_segment_to_wav(
    pcm_path: Path,
    output_path: Path,
    start: float,
    end: float,
    sample_rate: int = 16000,
    settings: "Settings | None" = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "ffmpeg",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{max(0.01, end - start):.3f}",
        "-i",
        str(pcm_path),
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    _append_filter(args, settings, vad_trim=False)
    args.extend(["-c:a", "pcm_s16le", str(output_path)])
    run_ffmpeg(args)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def make_chunks(duration: float, chunk_seconds: int, overlap_seconds: int) -> list[tuple[int, float, float]]:
    if duration <= 0:
        return []
    step = chunk_seconds - overlap_seconds
    chunks: list[tuple[int, float, float]] = []
    start = 0.0
    index = 0
    while start < duration:
        end = min(duration, start + chunk_seconds)
        chunks.append((index, start, end))
        if end >= duration:
            break
        start += step
        index += 1
    return chunks


def extract_wav_segment(
    source_wav: Path,
    output_path: Path,
    start: float,
    end: float,
    settings: "Settings | None" = None,
    *,
    apply_preprocessing: bool = False,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-to",
        f"{max(start, end):.3f}",
        "-i",
        str(source_wav),
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    if apply_preprocessing:
        _append_filter(args, settings, vad_trim=False)
    args.extend(["-c:a", "pcm_s16le", str(output_path)])
    run_ffmpeg(args)


async def extract_wav_segment_async(
    source_wav: Path,
    output_path: Path,
    start: float,
    end: float,
    settings: "Settings | None" = None,
    *,
    apply_preprocessing: bool = False,
) -> None:
    await asyncio.to_thread(
        extract_wav_segment,
        source_wav,
        output_path,
        start,
        end,
        settings,
        apply_preprocessing=apply_preprocessing,
    )


def estimate_pcm_duration(pcm_path: Path, sample_rate: int = 16000) -> float:
    if not pcm_path.exists():
        return 0.0
    return pcm_path.stat().st_size / float(sample_rate * 2)


def seconds_to_timestamp(seconds: float) -> str:
    seconds = max(0, seconds)
    mins, sec = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    return f"{int(hours):02d}:{int(mins):02d}:{sec:06.3f}"


def chunk_ready_count(duration: float, chunk_seconds: int, overlap_seconds: int) -> int:
    if duration < chunk_seconds:
        return 0
    step = chunk_seconds - overlap_seconds
    return int(math.floor((duration - chunk_seconds) / step)) + 1
