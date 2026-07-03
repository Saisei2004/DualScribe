from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import audio
from .config import get_settings
from .diarization import speaker_profiles_for_utterances
from .models import SpeakerProfile
from .processor import SessionProcessor
from .store import SessionStore
from .stt_service import CloudSttUnavailable, GoogleStreamingSttSession


settings = get_settings()
store = SessionStore(settings)
processor = SessionProcessor(settings, store)

app = FastAPI(title="Local Gemini STT Workbench")


class SpeakerNameUpdate(BaseModel):
    name: str


def ensure_speaker_profiles(state):
    if not state.utterances:
        return state
    derived = speaker_profiles_for_utterances(state.utterances, settings.max_speakers)
    changed = False
    for speaker_id, profile in derived.items():
        if speaker_id not in state.speakers:
            state.speakers[speaker_id] = profile
            changed = True
    if changed:
        store.save(state)
    return state


def refresh_live_recording_duration(state):
    state = ensure_speaker_profiles(state)
    if state.mode != "live" or state.status != "recording":
        return state
    pcm_path = Path(state.source_path) if state.source_path else settings.sessions_dir / state.id / "live.pcm"
    if not pcm_path.exists():
        return state
    duration = audio.estimate_pcm_duration(pcm_path, settings.sample_rate)
    if duration > state.duration + 0.25:
        state.duration = duration
        store.save(state)
    return state


@app.post("/api/sessions/upload")
async def upload_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    state = store.create("file")
    upload_path = processor.prepare_upload_path(state.id, file.filename or "upload.audio")
    await processor.save_upload(file, upload_path)
    state.add_log(f"uploaded {upload_path.name}")
    store.save(state)
    background_tasks.add_task(processor.process_uploaded_file, state.id, upload_path)
    return state


@app.post("/api/sessions/live")
async def create_live_session():
    state = store.create("live")
    state.status = "recording"
    state.add_log("live session created")
    store.save(state)
    return state


@app.get("/api/sessions")
async def list_sessions():
    return [refresh_live_recording_duration(state) for state in store.all()]


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    try:
        return refresh_live_recording_duration(store.get(session_id))
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found") from None


@app.post("/api/sessions/{session_id}/speakers/{speaker_id}")
async def update_speaker_name(session_id: str, speaker_id: str, update: SpeakerNameUpdate):
    try:
        state = store.get(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found") from None
    if speaker_id not in state.speakers:
        label = speaker_id.replace("SPEAKER_", "")
        state.speakers[speaker_id] = SpeakerProfile(id=speaker_id, label=label, name=update.name)
    else:
        state.speakers[speaker_id].name = update.name.strip() or state.speakers[speaker_id].label
    store.save(state)
    return state.speakers[speaker_id]


@app.post("/api/sessions/{session_id}/chunks/{chunk_index}/retry")
async def retry_chunk(session_id: str, chunk_index: int):
    try:
        state = store.get(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found") from None
    if state.status in {"recording", "processing"}:
        raise HTTPException(status_code=409, detail=f"session is {state.status}; retry after it settles")
    chunk = next((c for c in state.chunks if c.index == chunk_index), None)
    if chunk is None:
        raise HTTPException(status_code=404, detail="chunk not found")
    if chunk.status == "processing":
        raise HTTPException(status_code=409, detail="chunk is already processing")
    if not state.normalized_wav_path or not Path(state.normalized_wav_path).exists():
        raise HTTPException(status_code=409, detail="normalized audio is not ready")
    asyncio.create_task(processor.reprocess_chunk(session_id, chunk_index))
    state.add_log(f"chunk {chunk_index + 1} retry requested")
    store.save(state)
    return state


@app.post("/api/sessions/{session_id}/export")
async def export_session(session_id: str):
    try:
        path = processor.copy_session_to_outputs(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found") from None
    return {"path": str(path)}


@app.get("/api/sessions/{session_id}/audio")
async def session_audio(session_id: str):
    try:
        state = store.get(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found") from None
    if state.status == "recording":
        raise HTTPException(status_code=409, detail="session is recording")
    if state.normalized_wav_path and Path(state.normalized_wav_path).exists():
        return FileResponse(state.normalized_wav_path, media_type="audio/wav", filename=f"session-{session_id}.wav")
    raise HTTPException(status_code=404, detail="session audio is not ready")


@app.get("/api/sessions/{session_id}/utterances/{utterance_id}/audio")
async def utterance_audio(session_id: str, utterance_id: str):
    try:
        path = processor.extract_utterance_audio(session_id, utterance_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return FileResponse(path, media_type="audio/wav", filename=f"{utterance_id}.wav")


@app.websocket("/ws/live/{session_id}")
async def live_audio_ws(websocket: WebSocket, session_id: str):
    await websocket.accept()
    try:
        state = store.get(session_id)
    except KeyError:
        await websocket.send_json({"type": "error", "message": "session not found"})
        await websocket.close()
        return

    pcm_path = settings.sessions_dir / session_id / "live.pcm"
    pcm_path.parent.mkdir(parents=True, exist_ok=True)
    base_duration = audio.estimate_pcm_duration(pcm_path, settings.sample_rate)
    state.recording_revision += 1
    recording_revision = state.recording_revision
    for chunk in state.chunks:
        if chunk.status == "processing":
            chunk.status = "queued"
            chunk.error = None
    state.status = "recording"
    state.source_path = str(pcm_path)
    state.duration = base_duration
    state.add_log(
        f"recording {'resumed' if base_duration else 'started'} at {base_duration:.1f}s"
    )
    store.save(state)

    loop = asyncio.get_running_loop()
    stt_session: GoogleStreamingSttSession | None = None
    stt_enabled = settings.enable_cloud_stt
    stt_next_reconnect_at = 0.0
    stt_stream_started_at_audio = 0.0
    stt_restart_count = 0
    stop_requested = False

    async def safe_send(payload: dict) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    def on_stt_result(text: str, is_final: bool, stability: float | None = None) -> None:
        try:
            current = store.get(session_id)
            if is_final:
                current.live_transcript = (current.live_transcript + "\n" + text).strip()
                store.save(current)
            asyncio.run_coroutine_threadsafe(
                safe_send({"type": "stt", "text": text, "final": is_final, "stability": stability}),
                loop,
            )
        except Exception:
            pass

    def on_stt_error(message: str) -> None:
        nonlocal stt_next_reconnect_at
        stt_next_reconnect_at = loop.time() + settings.stt_stream_reconnect_backoff_seconds
        current = store.get(session_id)
        current.add_log(f"realtime STT unavailable: {message}")
        store.save(current)
        asyncio.run_coroutine_threadsafe(
            safe_send({"type": "log", "message": f"realtime STT unavailable: {message}"}),
            loop,
        )

    async def start_stt_session(reason: str, audio_position: float) -> GoogleStreamingSttSession | None:
        nonlocal stt_enabled, stt_next_reconnect_at, stt_restart_count, stt_session, stt_stream_started_at_audio
        if not stt_enabled:
            return None
        now = loop.time()
        if now < stt_next_reconnect_at:
            return None
        try:
            session = GoogleStreamingSttSession(settings, on_stt_result, on_stt_error)
            session.start()
            stt_session = session
            stt_stream_started_at_audio = audio_position
            if reason != "initial":
                stt_restart_count += 1
                message = f"realtime STT stream restarted: {reason} ({stt_restart_count})"
                current = store.get(session_id)
                current.add_log(message)
                store.save(current)
                await safe_send({"type": "log", "message": message})
            return session
        except CloudSttUnavailable as exc:
            stt_enabled = False
            current = store.get(session_id)
            current.add_log(str(exc))
            store.save(current)
            await safe_send({"type": "log", "message": str(exc)})
        except Exception as exc:
            stt_session = None
            stt_next_reconnect_at = loop.time() + settings.stt_stream_reconnect_backoff_seconds
            current = store.get(session_id)
            current.add_log(f"realtime STT start failed: {exc}")
            store.save(current)
            await safe_send({"type": "log", "message": f"realtime STT start failed: {exc}"})
        return None

    async def ensure_stt_session(audio_position: float) -> GoogleStreamingSttSession | None:
        nonlocal stt_session
        if not stt_enabled:
            return None
        reason: str | None = None
        if stt_session is None:
            reason = "initial"
        elif stt_session.ended:
            reason = "previous stream ended" if not stt_session.error else "previous stream error"
            stt_session = None
        elif audio_position - stt_stream_started_at_audio >= settings.stt_stream_rotation_seconds:
            reason = "rotation"
            old_session = stt_session
            stt_session = None
            old_session.close()
            await asyncio.to_thread(old_session.join, 0.2)
        if reason:
            return await start_stt_session(reason, audio_position)
        return stt_session

    live_tasks: list[asyncio.Task] = []
    bytes_written = 0
    last_duration_save_at = loop.time()
    step = settings.chunk_seconds - settings.overlap_seconds
    ready_chunk_count = audio.chunk_ready_count(base_duration, settings.chunk_seconds, settings.overlap_seconds)
    completed_chunk_indexes = {chunk.index for chunk in state.chunks if chunk.status == "done"}
    next_chunk_index = 0
    while next_chunk_index < ready_chunk_count and next_chunk_index in completed_chunk_indexes:
        next_chunk_index += 1

    async def save_recording_progress(duration: float) -> None:
        nonlocal last_duration_save_at
        now = loop.time()
        if now - last_duration_save_at < 1.0:
            return
        last_duration_save_at = now
        current = store.get(session_id)
        if current.recording_revision != recording_revision:
            return
        current.duration = duration
        current.status = "recording"
        store.save(current)

    try:
        with pcm_path.open("ab") as pcm_file:
            while True:
                message = await websocket.receive()
                if "bytes" in message and message["bytes"] is not None:
                    chunk = message["bytes"]
                    if not chunk:
                        continue
                    if bytes_written == 0:
                        current = store.get(session_id)
                        if current.final_summary or current.final_review_notes:
                            current.final_summary = ""
                            current.final_review_notes = ""
                            store.save(current)
                    pcm_file.write(chunk)
                    pcm_file.flush()
                    bytes_written += len(chunk)
                    duration = base_duration + bytes_written / float(settings.sample_rate * 2)
                    await save_recording_progress(duration)
                    active_stt = await ensure_stt_session(duration)
                    if active_stt:
                        active_stt.write(chunk)
                    while duration >= next_chunk_index * step + settings.chunk_seconds:
                        start = next_chunk_index * step
                        end = start + settings.chunk_seconds
                        live_tasks.append(
                            asyncio.create_task(
                                processor.process_live_chunk_from_pcm(session_id, pcm_path, next_chunk_index, start, end)
                            )
                        )
                        await websocket.send_json({"type": "chunk_queued", "index": next_chunk_index, "start": start, "end": end})
                        next_chunk_index += 1
                elif "text" in message and message["text"]:
                    try:
                        data = json.loads(message["text"])
                    except json.JSONDecodeError:
                        data = {}
                    if data.get("type") == "stop":
                        stop_requested = True
                        break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if stt_session:
            stt_session.close()
            await asyncio.to_thread(stt_session.join, 8.0)

    if live_tasks:
        await safe_send({"type": "log", "message": "queued chunk processing is finishing"})
        await asyncio.gather(*live_tasks, return_exceptions=True)

    duration = audio.estimate_pcm_duration(pcm_path, settings.sample_rate)
    state = store.get(session_id)
    if state.recording_revision != recording_revision:
        await safe_send({"type": "log", "message": "new recording started; old finalization deferred"})
        return
    if bytes_written == 0:
        state.duration = duration
        state.status = "done" if duration > 0 else "created"
        state.add_log("recording stopped without new audio")
        store.save(state)
        await safe_send({"type": "done_receiving", "session_id": session_id})
        try:
            await websocket.close()
        except RuntimeError:
            pass
        return
    if not stop_requested:
        state.duration = duration
        state.status = "done"
        state.add_log(f"recording connection closed at {duration:.1f}s; ready to append")
        store.save(state)
        await safe_send({"type": "done_receiving", "session_id": session_id})
        try:
            await websocket.close()
        except RuntimeError:
            pass
        return
    state.duration = duration
    state.status = "processing"
    state.add_log(f"recording stopped at {duration:.1f}s")
    store.save(state)
    await safe_send({"type": "processing", "duration": duration})
    asyncio.create_task(processor.process_live_pcm(session_id, pcm_path, recording_revision))
    await safe_send({"type": "done_receiving", "session_id": session_id})
    try:
        await websocket.close()
    except RuntimeError:
        pass


app.mount("/", StaticFiles(directory="static", html=True), name="static")
