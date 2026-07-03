from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

from .config import Settings
from .models import SessionState


class SessionStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionState] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for state_path in self.settings.sessions_dir.glob("*/session.json"):
            try:
                state = SessionState.model_validate_json(state_path.read_text())
                self._sessions[state.id] = state
            except Exception:
                continue

    def create(self, mode: str) -> SessionState:
        session_id = uuid.uuid4().hex[:12]
        session_dir = self.settings.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        state = SessionState(id=session_id, mode=mode)  # type: ignore[arg-type]
        with self._lock:
            self._sessions[session_id] = state
            self.save(state)
        return state

    def get(self, session_id: str) -> SessionState:
        with self._lock:
            state = self._sessions.get(session_id)
            if not state:
                state_path = self.settings.sessions_dir / session_id / "session.json"
                if state_path.exists():
                    state = SessionState.model_validate_json(state_path.read_text())
                    self._sessions[session_id] = state
            if not state:
                raise KeyError(session_id)
            return state

    def save(self, state: SessionState) -> None:
        with self._lock:
            state.touch()
            self._sessions[state.id] = state
            state_path = self.settings.sessions_dir / state.id / "session.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = state_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(state.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(state_path)

    def all(self) -> list[SessionState]:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda s: s.created_at, reverse=True)
