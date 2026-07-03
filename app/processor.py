from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from . import audio
from .config import Settings
from .diarization import DiarizationService, speaker_profiles_for_utterances
from .gemini_service import GeminiService
from .merge import merge_chunk_utterances
from .models import ChunkState, SessionState, SpeakerProfile, Utterance
from .store import SessionStore
from .stt_service import BatchSttService
from .text_alignment import align_utterances_to_stt


class SessionProcessor:
    def __init__(self, settings: Settings, store: SessionStore):
        self.settings = settings
        self.store = store
        self.gemini = GeminiService(settings)
        self.stt = BatchSttService(settings)
        self.diarization = DiarizationService(settings)
        self._diar_locks: dict[str, asyncio.Lock] = {}
        self._diar_done_duration: dict[str, float] = {}

    def _is_stale_live_revision(self, session_id: str, recording_revision: int | None) -> bool:
        if recording_revision is None:
            return False
        try:
            return self.store.get(session_id).recording_revision != recording_revision
        except KeyError:
            return True

    def _chunk_context(self, state: SessionState, chunk_index: int) -> tuple[str, list[str]]:
        """Tail text of the previous chunk + known speaker ids, used to prime Gemini."""
        previous = [utt for utt in state.utterances if utt.chunk_index == chunk_index - 1]
        tail = ""
        if previous:
            tail = "\n".join(f"{utt.speaker_id}: {utt.text}" for utt in previous[-6:])
        hints = sorted({utt.speaker_id for utt in state.utterances if utt.speaker_id})
        return tail, hints

    def _extend_stt_words(self, state: SessionState, words) -> None:
        """Extend session word stamps, skipping overlap-region duplicates."""
        seen = {(round(w.start, 2), round(w.end, 2), w.text) for w in state.stt_words}
        for word in words:
            key = (round(word.start, 2), round(word.end, 2), word.text)
            if key not in seen:
                seen.add(key)
                state.stt_words.append(word)
        state.stt_words.sort(key=lambda w: (w.start, w.end))

    def _speaker_profiles_preserving_names(
        self,
        utterances: list[Utterance],
        existing: dict[str, SpeakerProfile],
    ) -> dict[str, SpeakerProfile]:
        profiles = speaker_profiles_for_utterances(utterances, self.settings.max_speakers)
        for speaker_id, profile in profiles.items():
            old = existing.get(speaker_id)
            if not old:
                continue
            old_name = getattr(old, "name", None)
            old_suggested = getattr(old, "suggested_name", None)
            if old_name:
                profile.name = old_name
            if old_suggested:
                profile.suggested_name = old_suggested
        return profiles

    def _full_audio_snapshot(self, state: SessionState) -> Path | None:
        """WAV covering all audio recorded so far, for whole-session diarization."""
        if state.normalized_wav_path and Path(state.normalized_wav_path).exists():
            return Path(state.normalized_wav_path)
        source = Path(state.source_path) if state.source_path else None
        if source and source.suffix == ".pcm" and source.exists():
            snapshot = self.settings.sessions_dir / state.id / "diar-snapshot.wav"
            audio.pcm_to_wav16(source, snapshot, self.settings.sample_rate, self.settings)
            return snapshot
        return None

    @staticmethod
    def _stabilize_speaker_labels(previous: dict[str, str], utterances: list[Utterance]) -> None:
        """Remap fresh diarization labels so speakers keep the IDs they already had.

        Whole-session diarization is re-run as the audio grows; pyannote's raw
        cluster order (and therefore first-appearance order) can flip between
        runs, which would visibly swap SPEAKER_A/B mid-session. Greedily match
        new labels to old ones by utterance-overlap agreement instead.
        """
        if not previous:
            return
        counts: dict[tuple[str, str], int] = {}
        new_labels: set[str] = set()
        for utt in utterances:
            new_labels.add(utt.speaker_id)
            old = previous.get(utt.id)
            if old:
                counts[(utt.speaker_id, old)] = counts.get((utt.speaker_id, old), 0) + 1
        mapping: dict[str, str] = {}
        used_old: set[str] = set()
        for (new, old), _ in sorted(counts.items(), key=lambda item: -item[1]):
            if new in mapping or old in used_old:
                continue
            mapping[new] = old
            used_old.add(old)
        leftovers = [label for label in sorted(new_labels) if label not in mapping]
        for label in leftovers:
            if label not in used_old:
                mapping[label] = label
                used_old.add(label)
            else:
                for candidate in (f"SPEAKER_{ch}" for ch in "ABCDEFGH"):
                    if candidate not in used_old:
                        mapping[label] = candidate
                        used_old.add(candidate)
                        break
                else:
                    mapping[label] = label
        for utt in utterances:
            utt.speaker_id = mapping.get(utt.speaker_id, utt.speaker_id)

    async def _apply_global_diarization(
        self,
        session_id: str,
        recording_revision: int | None = None,
        force: bool = False,
    ) -> None:
        """Diarize the whole session audio recorded so far and reassign all utterances.

        Serialized per session; skipped when no meaningful new audio arrived since
        the previous run (two chunks finishing back-to-back coalesce into one run).
        """
        lock = self._diar_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if self._is_stale_live_revision(session_id, recording_revision):
                return
            state = self.store.get(session_id)
            if not state.utterances:
                return
            current_duration = float(state.duration or 0)
            if not force and current_duration - self._diar_done_duration.get(session_id, -1e9) < 1.0:
                return
            if self.settings.enable_pyannote and not self.diarization.has_huggingface_token():
                state.add_log("speaker diarization skipped: Hugging Face token is missing")
                self.store.save(state)
            wav_path = await asyncio.to_thread(self._full_audio_snapshot, state)
            diarization: list[tuple[float, float, str]] = []
            if wav_path is not None:
                diarization = await asyncio.to_thread(self.diarization.diarize, wav_path)
            if self._is_stale_live_revision(session_id, recording_revision):
                return
            state = self.store.get(session_id)
            previous = {utt.id: utt.speaker_id for utt in state.utterances}
            assigned, _ = self.diarization.assign_speakers(state.utterances, diarization)
            self._stabilize_speaker_labels(previous, assigned)
            state.utterances = assigned
            state.speakers = self._speaker_profiles_preserving_names(state.utterances, state.speakers)
            if diarization:
                state.add_log(f"全体話者分離を更新 ({len(diarization)} segments / {current_duration:.0f}s)")
            elif self.settings.enable_pyannote:
                state.add_log("全体話者分離: pyannote結果なし（Gemini話者推定を使用）")
            self.store.save(state)
            self._diar_done_duration[session_id] = current_duration

    def _schedule_global_diarization(self, session_id: str, recording_revision: int | None = None) -> None:
        async def run() -> None:
            try:
                await self._apply_global_diarization(session_id, recording_revision)
            except Exception as exc:
                try:
                    state = self.store.get(session_id)
                    state.add_log(f"全体話者分離 ERROR: {exc}")
                    self.store.save(state)
                except KeyError:
                    pass

        asyncio.create_task(run())

    async def process_uploaded_file(self, session_id: str, upload_path: Path) -> None:
        state = self.store.get(session_id)
        try:
            state.status = "processing"
            state.source_path = str(upload_path)
            state.add_log("音声ファイルを薄く前処理して正規化しています")
            self.store.save(state)
            wav_path = self.settings.sessions_dir / session_id / "source.wav"
            await asyncio.to_thread(audio.normalize_to_wav16, upload_path, wav_path, self.settings)
            state.normalized_wav_path = str(wav_path)
            state.duration = audio.wav_duration(wav_path)
            state.chunks = [
                ChunkState(index=i, start=start, end=end)
                for i, start, end in audio.make_chunks(
                    state.duration, self.settings.chunk_seconds, self.settings.overlap_seconds
                )
            ]
            state.add_log(f"{len(state.chunks)}個の5分チャンクを作成しました")
            self.store.save(state)
            await self._process_all_chunks(state)
        except Exception as exc:
            state.status = "error"
            state.add_log(f"ERROR: {exc}")
            self.store.save(state)

    async def process_live_pcm(self, session_id: str, pcm_path: Path, recording_revision: int | None = None) -> None:
        state = self.store.get(session_id)
        try:
            if self._is_stale_live_revision(session_id, recording_revision):
                return
            state.status = "processing"
            wav_path = self.settings.sessions_dir / session_id / "source.wav"
            state.add_log("録音PCMを薄く前処理してWAVに変換しています")
            self.store.save(state)
            await asyncio.to_thread(audio.pcm_to_wav16, pcm_path, wav_path, self.settings.sample_rate, self.settings)
            if self._is_stale_live_revision(session_id, recording_revision):
                return
            state.source_path = str(pcm_path)
            state.normalized_wav_path = str(wav_path)
            state.duration = audio.wav_duration(wav_path)
            old_chunks = {chunk.index: chunk for chunk in state.chunks}
            new_chunks = [
                ChunkState(index=i, start=start, end=end)
                for i, start, end in audio.make_chunks(
                    state.duration, self.settings.chunk_seconds, self.settings.overlap_seconds
                )
            ]
            if not new_chunks and state.duration > 0:
                new_chunks = [ChunkState(index=0, start=0, end=state.duration)]
            merged_chunks: list[ChunkState] = []
            for chunk in new_chunks:
                old = old_chunks.get(chunk.index)
                if (
                    old
                    and old.status == "done"
                    and abs(old.start - chunk.start) < 0.05
                    and abs(old.end - chunk.end) < 0.05
                ):
                    old.start = chunk.start
                    old.end = chunk.end
                    merged_chunks.append(old)
                else:
                    merged_chunks.append(chunk)
            state.chunks = merged_chunks
            self.store.save(state)
            await self._process_all_chunks(state, recording_revision)
        except Exception as exc:
            if self._is_stale_live_revision(session_id, recording_revision):
                return
            state.status = "error"
            state.add_log(f"ERROR: {exc}")
            self.store.save(state)

    async def _process_all_chunks(self, state: SessionState, recording_revision: int | None = None) -> None:
        semaphore = asyncio.Semaphore(self.settings.chunk_concurrency)

        async def one(chunk: ChunkState) -> None:
            if self._is_stale_live_revision(state.id, recording_revision):
                return
            if chunk.status == "done":
                return
            async with semaphore:
                await self._process_chunk(state.id, chunk.index)

        await asyncio.gather(*(one(chunk) for chunk in state.chunks))
        if self._is_stale_live_revision(state.id, recording_revision):
            return
        await self._finalize(state.id, recording_revision)

    async def process_live_chunk_from_pcm(self, session_id: str, pcm_path: Path, index: int, start: float, end: float) -> None:
        state = self.store.get(session_id)
        existing = next((chunk for chunk in state.chunks if chunk.index == index), None)
        if existing and existing.status in {"processing", "done"}:
            return
        if not existing:
            state.chunks.append(ChunkState(index=index, start=start, end=end))
            state.chunks.sort(key=lambda chunk: chunk.index)
        state.source_path = str(pcm_path)
        state.status = "recording"
        self.store.save(state)
        chunk = self.store.get(session_id).chunks[index]
        chunk.status = "processing"
        self.store.save(self.store.get(session_id))
        chunk_path = self.settings.sessions_dir / session_id / "chunks" / f"chunk-{index:04d}.wav"
        try:
            await asyncio.to_thread(
                audio.extract_pcm_segment_to_wav,
                pcm_path,
                chunk_path,
                start,
                end,
                self.settings.sample_rate,
                self.settings,
            )
            context_tail, speaker_hints = self._chunk_context(self.store.get(session_id), index)
            gemini_task = asyncio.to_thread(
                self.gemini.transcribe_chunk, chunk_path, start, index, context_tail, speaker_hints
            )
            stt_task = asyncio.to_thread(self.stt.transcribe_wav_streaming, chunk_path, start)
            utterances, transcript, notes = await gemini_task
            words = await stt_task
            state = self.store.get(session_id)
            self._extend_stt_words(state, words)
            if words:
                utterances = await asyncio.to_thread(align_utterances_to_stt, utterances, words)
            current = [utt for utt in state.utterances if utt.chunk_index != index]
            state.utterances = merge_chunk_utterances(
                current,
                utterances,
                start,
                end,
                self.settings.overlap_seconds,
                self.settings.chunk_seconds,
            )
            for utt in state.utterances:
                utt.audio_url = f"/api/sessions/{session_id}/utterances/{utt.id}/audio"
            state.chunks[index].status = "done"
            state.chunks[index].transcript = transcript
            state.chunks[index].utterance_ids = [utt.id for utt in utterances]
            if notes:
                state.add_log(f"live chunk {index + 1} notes: {' / '.join(notes[:3])}")
            state.running_summary = await asyncio.to_thread(
                self.gemini.update_summary,
                "\n".join(utt.text for utt in state.utterances),
                state.running_summary,
            )
            state.speakers = self._speaker_profiles_preserving_names(state.utterances, state.speakers)
            self.store.save(state)
            self._schedule_global_diarization(session_id)
        except Exception as exc:
            state = self.store.get(session_id)
            state.chunks[index].status = "error"
            state.chunks[index].error = str(exc)
            state.add_log(f"live chunk {index + 1} ERROR: {exc}")
            self.store.save(state)

    async def _process_chunk(self, session_id: str, chunk_index: int) -> None:
        state = self.store.get(session_id)
        chunk = state.chunks[chunk_index]
        chunk.status = "processing"
        state.add_log(f"chunk {chunk.index + 1}/{len(state.chunks)} processing {chunk.start:.1f}-{chunk.end:.1f}s")
        self.store.save(state)
        chunk_path = self.settings.sessions_dir / session_id / "chunks" / f"chunk-{chunk.index:04d}.wav"
        try:
            await audio.extract_wav_segment_async(
                Path(state.normalized_wav_path or ""),
                chunk_path,
                chunk.start,
                chunk.end,
            )
            context_tail, speaker_hints = self._chunk_context(self.store.get(session_id), chunk.index)
            gemini_task = asyncio.to_thread(
                self.gemini.transcribe_chunk, chunk_path, chunk.start, chunk.index, context_tail, speaker_hints
            )
            stt_task = asyncio.to_thread(self.stt.transcribe_wav_streaming, chunk_path, chunk.start)
            utterances, transcript, notes = await gemini_task
            words = await stt_task
            state = self.store.get(session_id)
            self._extend_stt_words(state, words)
            if words:
                utterances = await asyncio.to_thread(align_utterances_to_stt, utterances, words)
            current = [utt for utt in state.utterances if utt.chunk_index != chunk.index]
            state.utterances = merge_chunk_utterances(
                current,
                utterances,
                chunk.start,
                chunk.end,
                self.settings.overlap_seconds,
                self.settings.chunk_seconds,
            )
            for utt in state.utterances:
                utt.audio_url = f"/api/sessions/{session_id}/utterances/{utt.id}/audio"
            chunk.status = "done"
            chunk.transcript = transcript
            chunk.utterance_ids = [utt.id for utt in utterances]
            if notes:
                state.add_log(f"chunk {chunk.index + 1} notes: {' / '.join(notes[:3])}")
            state.running_summary = await asyncio.to_thread(
                self.gemini.update_summary,
                "\n".join(utt.text for utt in state.utterances),
                state.running_summary,
            )
            state.speakers = self._speaker_profiles_preserving_names(state.utterances, state.speakers)
            self.store.save(state)
            self._schedule_global_diarization(session_id)
        except Exception as exc:
            state = self.store.get(session_id)
            state.chunks[chunk_index].status = "error"
            state.chunks[chunk_index].error = str(exc)
            state.add_log(f"chunk {chunk_index + 1} ERROR: {exc}")
            self.store.save(state)

    async def _finalize(self, session_id: str, recording_revision: int | None = None) -> None:
        if self._is_stale_live_revision(session_id, recording_revision):
            return
        state = self.store.get(session_id)
        state.add_log("全体話者分離を実行しています")
        self.store.save(state)
        await self._apply_global_diarization(session_id, recording_revision, force=True)
        if self._is_stale_live_revision(session_id, recording_revision):
            return
        state = self.store.get(session_id)
        if not state.speakers:
            state.speakers = speaker_profiles_for_utterances(state.utterances, self.settings.max_speakers)
        state.add_log("Flashで全体校正と最終要約を実行しています")
        self.store.save(state)
        reviewed, speaker_names, summary, notes = await asyncio.to_thread(self.gemini.final_review, state.utterances)
        if self._is_stale_live_revision(session_id, recording_revision):
            return
        state.utterances = reviewed
        state.speakers = self._speaker_profiles_preserving_names(state.utterances, state.speakers)
        for speaker_id, name in speaker_names.items():
            profile = state.speakers.get(speaker_id)
            if not profile or not name:
                continue
            profile.suggested_name = name
            # Only promote the LLM suggestion when the user has not renamed the speaker.
            if not profile.name or profile.name == profile.label:
                profile.name = name
        state.final_summary = summary or state.running_summary
        state.final_review_notes = notes
        for utt in state.utterances:
            utt.audio_url = f"/api/sessions/{session_id}/utterances/{utt.id}/audio"
        state.status = "done" if all(chunk.status != "processing" for chunk in state.chunks) else "processing"
        state.add_log("処理が完了しました")
        self.store.save(state)

    async def reprocess_chunk(self, session_id: str, chunk_index: int) -> None:
        """Re-run a single failed (or stale) chunk, then refresh the final review."""
        state = self.store.get(session_id)
        chunk = next((c for c in state.chunks if c.index == chunk_index), None)
        if chunk is None:
            raise KeyError(f"chunk {chunk_index}")
        chunk.status = "queued"
        chunk.error = None
        state.status = "processing"
        state.add_log(f"chunk {chunk_index + 1} を再処理します")
        self.store.save(state)
        try:
            await self._process_chunk(session_id, chunk_index)
            await self._finalize(session_id)
        except Exception as exc:
            state = self.store.get(session_id)
            state.status = "error"
            state.add_log(f"chunk {chunk_index + 1} 再処理 ERROR: {exc}")
            self.store.save(state)

    def prepare_upload_path(self, session_id: str, filename: str) -> Path:
        safe_name = Path(filename).name or "upload.audio"
        return self.settings.sessions_dir / session_id / "uploads" / safe_name

    async def save_upload(self, upload_file, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            while True:
                chunk = await upload_file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

    def extract_utterance_audio(self, session_id: str, utterance_id: str) -> Path:
        state = self.store.get(session_id)
        source = Path(state.normalized_wav_path or "")
        utterance = next((utt for utt in state.utterances if utt.id == utterance_id), None)
        if not utterance:
            raise FileNotFoundError(utterance_id)
        out_path = self.settings.sessions_dir / session_id / "clips" / f"{utterance_id}.wav"
        if not out_path.exists():
            if source.exists():
                audio.extract_wav_segment(source, out_path, utterance.start, utterance.end)
            elif state.source_path and Path(state.source_path).suffix == ".pcm" and Path(state.source_path).exists():
                audio.extract_pcm_segment_to_wav(
                    Path(state.source_path),
                    out_path,
                    utterance.start,
                    utterance.end,
                    self.settings.sample_rate,
                    self.settings,
                )
            else:
                raise FileNotFoundError("source audio is not ready")
        return out_path

    def copy_session_to_outputs(self, session_id: str) -> Path:
        source = self.settings.sessions_dir / session_id / "session.json"
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        target = out_dir / f"session-{session_id}.json"
        shutil.copyfile(source, target)
        return target
