"use strict";

// ---- constants (backend defaults: chunk 300s / overlap 15s) ----
const CHUNK_SECONDS = 300;
const CHUNK_STEP_SECONDS = 285;
const ACTIVE_LIVE_SESSION_KEY = "gcpGeminiStt.activeLiveSessionId";
const BYTES_PER_SECOND = 16000 * 2; // 16kHz mono Int16

const SPEAKER_PALETTE = {
  A: "#38bdf8",
  B: "#a78bfa",
  C: "#34d399",
  D: "#fbbf24",
  E: "#fb7185",
  F: "#22d3ee",
  G: "#f472b6",
  H: "#a3e635",
};

const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  sessionId: null,
  pollTimer: null,
  pollGeneration: 0,
  pollFailures: 0,
  ws: null,
  audioContext: null,
  processor: null,
  source: null,
  stream: null,
  recording: false,
  starting: false,
  recordingAttempt: 0,
  intentionalStop: false,
  lastSession: null,
  utteranceData: new Map(),
  lastUtteranceCount: 0,
  view: "stream",
  focusIndex: -1,
  followPlayback: true,
  deckReady: false,
  deckKey: null,
  deckPlaying: false,
  playFrame: null,
  clipPlayer: null,
  clipUtteranceId: null,
  waveform: [],
  waveFrame: null,
  recBaseDuration: 0,
  recBytesSent: 0,
  recTicker: null,
  queuedChunkCount: 0,
  timelineSignature: "",
  paletteIndex: 0,
  paletteItems: [],
  live: null, // initialized via resetLiveRecognitionState
};

const els = {};
for (const id of [
  "fileInput", "recordButton", "stopButton", "newSessionButton", "exportButton",
  "sessionsButton", "paletteButton", "sessionStatus", "liveDeck", "liveBadge",
  "liveModeLabel", "liveLatencyLabel", "liveMainText", "livePartialText",
  "livePartialMeta", "liveFinalText", "viewFocusButton", "viewStreamButton",
  "copyButton", "focusView", "focusPrev", "focusCard", "focusAvatar",
  "focusSpeaker", "focusTime", "focusConfidence", "focusPlayButton", "focusText",
  "focusPrevButton", "focusNextButton", "focusNext", "focusCounter", "streamView",
  "utteranceList", "jumpLatest", "followPill", "summaryText", "speakerList",
  "notesText", "logList", "playButton", "playClock", "statDuration", "chunkRail",
  "timeline", "timelineCanvas", "playhead", "timelineTip", "statState",
  "statSpeakers", "statChunks", "nextChunkChip", "statNextChunk", "palette",
  "speakerLegend", "timeRuler",
  "paletteInput", "paletteResults", "sessionsDrawer", "sessionsList",
  "dropOverlay", "toastHost", "commandbar", "waveCanvas", "cursorGlow",
]) {
  els[id] = document.getElementById(id);
}
els.recordLabel = els.recordButton.querySelector(".rec-label");
els.fileButton = els.fileInput.closest(".file-button");
els.dock = document.querySelector(".dock");
els.transport = document.getElementById("transport");

const deck = new Audio();
deck.preload = "metadata";

// roundRect fallback for older Safari/Firefox so one missing API can't take
// down the whole render pass
if (typeof CanvasRenderingContext2D !== "undefined" && !CanvasRenderingContext2D.prototype.roundRect) {
  CanvasRenderingContext2D.prototype.roundRect = function roundRect(x, y, w, h) {
    this.rect(x, y, w, h);
    return this;
  };
}

// ---------- utilities ----------

function formatTime(seconds) {
  let value = Math.max(0, Number(seconds) || 0);
  value = Math.round(value * 10) / 10;
  const h = Math.floor(value / 3600);
  const m = Math.floor((value % 3600) / 60);
  const s = (value % 60).toFixed(1).padStart(4, "0");
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${s}`;
}

function formatShortTime(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  const m = Math.floor(value / 60);
  const s = Math.floor(value % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatCountdown(seconds) {
  const value = Math.max(0, Math.ceil(Number(seconds) || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function textLength(text) {
  return Array.from(text || "").length;
}

function sliceByChars(text, count) {
  return Array.from(text || "").slice(0, Math.max(0, count)).join("");
}

function escapeHtml(text) {
  return (text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function speakerColor(speakerId) {
  const label = (speakerId || "SPEAKER_A").replace("SPEAKER_", "");
  return SPEAKER_PALETTE[label[0]] || "#38bdf8";
}

function speakerLabel(session, speakerId) {
  const profile = session && session.speakers && session.speakers[speakerId];
  const fallback = (speakerId || "SPEAKER_A").replace("SPEAKER_", "");
  return profile ? profile.label || fallback : fallback;
}

function speakerName(session, speakerId) {
  const profile = session && session.speakers && session.speakers[speakerId];
  const fallback = (speakerId || "SPEAKER_A").replace("SPEAKER_", "");
  return profile ? profile.name || profile.label || speakerId : fallback;
}

function setStatus(text) {
  els.sessionStatus.textContent = text;
}

function showToast(message, kind = "info", ttl = 4200) {
  const toast = document.createElement("div");
  toast.className = `toast ${kind}`;
  toast.textContent = message;
  els.toastHost.appendChild(toast);
  while (els.toastHost.children.length > 4) {
    els.toastHost.firstChild.remove();
  }
  setTimeout(() => {
    toast.classList.add("fade");
    setTimeout(() => toast.remove(), 450);
  }, ttl);
}

function setPanelText(node, text, fallback) {
  const value = (text || "").trim();
  node.textContent = value || fallback;
  node.classList.toggle("empty", !value);
}

function setStateBadge(value) {
  els.statState.textContent = value;
  els.statState.className = `hud-state ${value}`;
}

function isBusy() {
  return state.recording || state.starting;
}

function statusText(session) {
  if (!session) return "未開始";
  const chunks = session.chunks || [];
  const done = chunks.filter((chunk) => chunk.status === "done").length;
  const duration = session.duration ? ` / ${formatTime(session.duration)}` : "";
  return `${session.id} — ${session.mode} / ${session.status} / chunks ${done}/${chunks.length}${duration}`;
}

// ---------- polling ----------

function clearPolling() {
  state.pollGeneration += 1;
  if (!state.pollTimer) return;
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

function startPolling(sessionId) {
  clearPolling();
  const generation = state.pollGeneration;
  state.pollFailures = 0;
  pollSession(sessionId, generation);
  state.pollTimer = setInterval(() => pollSession(sessionId, generation), 1200);
}

async function pollSession(sessionId, generation) {
  let res;
  try {
    res = await fetch(`/api/sessions/${sessionId}`);
  } catch {
    return;
  }
  if (generation !== state.pollGeneration || sessionId !== state.sessionId) return;
  if (!res.ok) {
    state.pollFailures += 1;
    if (res.status === 404 && state.pollFailures >= 4) {
      clearPolling();
      showToast(`セッション ${sessionId} が見つかりません。ポーリングを停止しました。`, "error");
    }
    return;
  }
  state.pollFailures = 0;
  const session = await res.json();
  if (generation !== state.pollGeneration || sessionId !== state.sessionId) return;
  state.lastSession = session;
  renderSession(session);
  const idleStatus =
    session.status === "done" ||
    session.status === "error" ||
    (session.status === "created" && session.mode === "live");
  if (idleStatus && !isBusy()) {
    clearPolling();
  }
}

async function getCurrentSession() {
  if (!state.sessionId) return null;
  if (state.lastSession && state.lastSession.id === state.sessionId) return state.lastSession;
  const res = await fetch(`/api/sessions/${state.sessionId}`);
  if (!res.ok) return null;
  const session = await res.json();
  state.lastSession = session;
  return session;
}

// ---------- top-level render ----------

function renderSession(session) {
  setStatus(statusText(session));
  const chunks = session.chunks || [];
  const done = chunks.filter((chunk) => chunk.status === "done").length;
  if (!state.recording) {
    els.statDuration.textContent = formatTime(session.duration || 0);
  }
  els.statChunks.textContent = `${done}/${chunks.length}`;
  const speakerIds = new Set((session.utterances || []).map((u) => u.speaker_id).filter(Boolean));
  Object.keys(session.speakers || {}).forEach((id) => speakerIds.add(id));
  els.statSpeakers.textContent = String(speakerIds.size || 0);
  if (!state.recording) {
    setStateBadge(session.status || "idle");
    renderNextChunkCountdown(session.duration || 0);
  }
  if (session.mode === "live" && session.live_transcript && !state.recording && !state.live.committedFinal) {
    hydrateLiveRecognitionState(session);
  }

  state.utteranceData = new Map((session.utterances || []).map((utt) => [utt.id, utt]));

  renderChunks(chunks);
  renderTimeline(session);
  renderLegend(session);
  renderFocus(session);
  if (state.view === "stream") renderStream(session);
  renderSpeakers(session);
  renderLogs(session.logs || []);
  setPanelText(els.summaryText, session.final_summary || session.running_summary, "要約は5分チャンク処理後に表示されます。");
  setPanelText(els.notesText, session.final_review_notes, "最終校正メモは録音停止後に表示されます。");
  maybeLoadDeck(session);
  updateButtons(session);

  const list = session.utterances || [];
  if (state.focusIndex >= list.length) {
    // merge/review can shrink or reorder the list between polls
    setFocusIndex(list.length - 1, { silent: true });
  }
  if (list.length > state.lastUtteranceCount) {
    if (state.focusIndex === -1) {
      setFocusIndex(state.recording ? list.length - 1 : 0, { silent: true });
    } else if (isBusy() && state.followPlayback) {
      setFocusIndex(list.length - 1, { silent: true });
    }
  }
  state.lastUtteranceCount = list.length;
}

function renderNextChunkCountdown(duration) {
  const session = state.lastSession;
  const active = state.recording || (session && session.status === "recording");
  els.nextChunkChip.hidden = !active;
  if (!active) return;
  const chunkCount = Math.max((session && (session.chunks || []).length) || 0, state.queuedChunkCount);
  const boundary = chunkCount * CHUNK_STEP_SECONDS + CHUNK_SECONDS;
  els.statNextChunk.textContent = formatCountdown(boundary - duration);
}

function renderChunks(chunks) {
  els.chunkRail.replaceChildren();
  if (!chunks.length) {
    const chunk = document.createElement("div");
    chunk.className = "chunk";
    els.chunkRail.appendChild(chunk);
    return;
  }
  for (const item of chunks) {
    const chunk = document.createElement("div");
    chunk.className = `chunk ${item.status}`;
    chunk.title = `chunk ${item.index + 1}: ${formatTime(item.start)}-${formatTime(item.end)} ${item.status}${item.error ? `\n${item.error}\nクリックで再処理` : ""}`;
    if (item.status === "error") {
      chunk.addEventListener("click", () => retryChunk(item.index));
    }
    els.chunkRail.appendChild(chunk);
  }
}

async function retryChunk(index) {
  if (!state.sessionId || isBusy()) return;
  try {
    const res = await fetch(`/api/sessions/${state.sessionId}/chunks/${index}/retry`, { method: "POST" });
    if (!res.ok) throw new Error((await res.text()) || res.statusText);
    showToast(`チャンク #${index + 1} を再処理しています…`, "info");
    startPolling(state.sessionId);
  } catch (err) {
    showToast(`再処理を開始できませんでした: ${err.message}`, "error");
  }
}

// ---------- timeline ----------

function timelineSignature(session) {
  const utts = session.utterances || [];
  const chunkSig = (session.chunks || []).map((c) => c.status[0]).join("");
  // aggregate of times/speakers so same-length content changes (final review,
  // diarization rewrite) still trigger a redraw
  let agg = 0;
  for (const u of utts) {
    const speakerCode = (u.speaker_id || "").charCodeAt(8) || 0;
    agg = (agg + Math.round(u.start * 10) + Math.round(u.end * 10) + speakerCode) % 1e9;
  }
  return `${session.id}:${utts.length}:${agg}:${Math.round((session.duration || 0) * 2)}:${chunkSig}:${state.focusIndex}`;
}

function renderTimeline(session, force = false) {
  const signature = timelineSignature(session);
  if (!force && signature === state.timelineSignature) return;
  state.timelineSignature = signature;

  const canvas = els.timelineCanvas;
  const rect = els.timeline.getBoundingClientRect();
  if (rect.width < 10) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.round(rect.width * dpr);
  const H = Math.round(rect.height * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  const duration = Math.max(1, session.duration || 0);
  const utts = session.utterances || [];

  // chunk boundary ticks
  ctx.strokeStyle = "rgba(160, 175, 210, 0.14)";
  ctx.lineWidth = 1;
  for (let t = CHUNK_STEP_SECONDS; t < duration; t += CHUNK_STEP_SECONDS) {
    const x = Math.round((t / duration) * W) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }

  // speaker lanes in order of appearance
  const laneOf = new Map();
  for (const utt of utts) {
    const sid = utt.speaker_id || "SPEAKER_A";
    if (!laneOf.has(sid)) laneOf.set(sid, laneOf.size);
  }
  const lanes = Math.max(1, Math.min(8, laneOf.size));
  const padY = 4 * dpr;
  const laneH = (H - padY * 2) / lanes;

  utts.forEach((utt, i) => {
    const lane = Math.min(lanes - 1, laneOf.get(utt.speaker_id || "SPEAKER_A") || 0);
    const x = (utt.start / duration) * W;
    const w = Math.max(2 * dpr, ((utt.end - utt.start) / duration) * W);
    const y = padY + lane * laneH + laneH * 0.18;
    const h = laneH * 0.64;
    const low = utt.align_confidence != null && utt.align_confidence < 0.5;
    ctx.globalAlpha = low ? 0.35 : 0.85;
    ctx.fillStyle = speakerColor(utt.speaker_id);
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 2 * dpr);
    ctx.fill();
    if (i === state.focusIndex) {
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      ctx.roundRect(x - dpr, y - dpr, w + dpr * 2, h + dpr * 2, 3 * dpr);
      ctx.stroke();
    }
  });
  ctx.globalAlpha = 1;

  // recorded-extent shading while recording
  if (state.recording || session.status === "recording") {
    ctx.fillStyle = "rgba(255, 69, 58, 0.08)";
    ctx.fillRect(0, 0, W, H);
  }

  renderTimeRuler(duration > 1 ? duration : 0);
}

function renderLegend(session) {
  const speakers = Object.values(collectSpeakerMap(session));
  els.speakerLegend.replaceChildren();
  if (!speakers.length) return;
  for (const speaker of speakers.slice(0, 8)) {
    const chip = document.createElement("span");
    chip.className = "legend-chip";
    chip.style.setProperty("--chip-color", speakerColor(speaker.id));
    const dot = document.createElement("i");
    chip.appendChild(dot);
    chip.appendChild(document.createTextNode(speaker.name || speaker.label || speaker.id));
    chip.title = `${speaker.id} — タイムライン/カードのこの色がこの話者`;
    els.speakerLegend.appendChild(chip);
  }
}

function renderTimeRuler(duration) {
  els.timeRuler.replaceChildren();
  if (!(duration > 0)) return;
  const steps = [15, 30, 60, 120, 300, 600, 900, 1800, 3600];
  const step = steps.find((s) => duration / s <= 8) || 3600;
  for (let t = 0; t <= duration; t += step) {
    const tick = document.createElement("span");
    tick.textContent = formatShortTime(t);
    tick.style.left = `${(t / duration) * 100}%`;
    els.timeRuler.appendChild(tick);
  }
}

function timeAtTimelineEvent(event) {
  const rect = els.timeline.getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const duration = (state.lastSession && state.lastSession.duration) || 0;
  return ratio * duration;
}

function utteranceIndexAtTime(time) {
  const utts = (state.lastSession && state.lastSession.utterances) || [];
  if (!utts.length) return -1;
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < utts.length; i += 1) {
    const u = utts[i];
    if (u.start <= time && time <= u.end) return i;
    const dist = time < u.start ? u.start - time : time - u.end;
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
  }
  return best;
}

els.timeline.addEventListener("click", (event) => {
  const session = state.lastSession;
  if (!session || !(session.duration > 0)) return;
  const time = timeAtTimelineEvent(event);
  const index = utteranceIndexAtTime(time);
  breakFollow();
  if (index >= 0) setFocusIndex(index);
  if (state.deckReady) {
    deck.currentTime = Math.min(time, Math.max(0, (deck.duration || time) - 0.05));
    updatePlayhead();
  }
});

els.timeline.addEventListener("pointermove", (event) => {
  const session = state.lastSession;
  if (!session || !(session.duration > 0)) {
    els.timelineTip.hidden = true;
    return;
  }
  const rect = els.timeline.getBoundingClientRect();
  const time = timeAtTimelineEvent(event);
  const index = utteranceIndexAtTime(time);
  const utt = index >= 0 ? (session.utterances || [])[index] : null;
  const label = utt && utt.start - 4 <= time && time <= utt.end + 4 ? ` ・ ${speakerName(session, utt.speaker_id)}` : "";
  els.timelineTip.textContent = `${formatShortTime(time)}${label}`;
  els.timelineTip.style.left = `${event.clientX - rect.left}px`;
  els.timelineTip.hidden = false;
});

els.timeline.addEventListener("pointerleave", () => {
  els.timelineTip.hidden = true;
});

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => {
    if (state.lastSession) renderTimeline(state.lastSession, true);
  }).observe(els.timeline);
}

// ---------- playback deck ----------

function maybeLoadDeck(session) {
  const settled = session.status === "done" || session.status === "error";
  if (!settled) {
    if (state.deckReady && session.id === (state.deckKey || "").split(":")[0] && session.status === "recording") {
      unloadDeck();
    }
    return;
  }
  const key = `${session.id}:${session.status}`;
  if (state.deckKey === key) return;
  state.deckKey = key;
  state.deckReady = false;
  deck.src = `/api/sessions/${session.id}/audio`;
  deck.load();
}

function unloadDeck() {
  pauseDeck();
  state.deckReady = false;
  state.deckKey = null;
  deck.removeAttribute("src");
  deck.load(); // abort any in-flight load so a stale loadedmetadata can't revive the deck
  els.playhead.hidden = true;
  els.playButton.disabled = true;
  els.playClock.textContent = "00:00:00.0";
}

deck.addEventListener("loadedmetadata", () => {
  if (!state.deckKey) return; // unloaded while the metadata request was in flight
  state.deckReady = true;
  els.playButton.disabled = isBusy();
  els.playhead.hidden = false;
  updatePlayhead();
});

deck.addEventListener("error", () => {
  state.deckReady = false;
  els.playButton.disabled = true;
  els.playhead.hidden = true;
});

deck.addEventListener("play", () => {
  state.deckPlaying = true;
  els.playButton.textContent = "❚❚";
  startPlayheadLoop();
});

deck.addEventListener("pause", () => {
  state.deckPlaying = false;
  els.playButton.textContent = "▶";
  stopPlayheadLoop();
  updatePlayhead();
  syncCurrentHighlights();
});

deck.addEventListener("ended", () => {
  state.deckPlaying = false;
  els.playButton.textContent = "▶";
  stopPlayheadLoop();
});

function pauseDeck() {
  if (!deck.paused) deck.pause();
}

function toggleDeck() {
  if (!state.deckReady || isBusy()) return;
  if (deck.paused) {
    stopClip();
    const session = state.lastSession;
    if (state.focusIndex >= 0 && session && deck.currentTime < 0.05) {
      const utt = (session.utterances || [])[state.focusIndex];
      if (utt) deck.currentTime = utt.start;
    }
    deck.play().catch((err) => showToast(`再生できません: ${err.message}`, "error"));
  } else {
    deck.pause();
  }
}

function playFrom(time) {
  if (!state.deckReady || isBusy()) return false;
  stopClip();
  deck.currentTime = Math.max(0, time);
  deck.play().catch((err) => showToast(`再生できません: ${err.message}`, "error"));
  return true;
}

function startPlayheadLoop() {
  if (state.playFrame) return;
  const tick = () => {
    state.playFrame = null;
    if (!state.deckPlaying) return;
    updatePlayhead();
    if (state.followPlayback) followPlayhead();
    state.playFrame = requestAnimationFrame(tick);
  };
  state.playFrame = requestAnimationFrame(tick);
}

function stopPlayheadLoop() {
  if (state.playFrame) {
    cancelAnimationFrame(state.playFrame);
    state.playFrame = null;
  }
}

function updatePlayhead() {
  const session = state.lastSession;
  if (!session || !(session.duration > 0) || !state.deckReady) return;
  const ratio = Math.min(1, deck.currentTime / session.duration);
  const width = els.timeline.getBoundingClientRect().width;
  els.playhead.style.transform = `translateX(${ratio * width}px)`;
  els.playClock.textContent = formatTime(deck.currentTime);
}

function followPlayhead() {
  const session = state.lastSession;
  if (!session) return;
  const utts = session.utterances || [];
  if (!utts.length) return;
  const t = deck.currentTime;
  const current = state.focusIndex >= 0 ? utts[state.focusIndex] : null;
  if (current && current.start <= t && t <= current.end) return;
  const index = utteranceIndexAtTime(t);
  if (index >= 0 && index !== state.focusIndex) {
    setFocusIndex(index, { silent: true });
  }
}

function breakFollow() {
  if (!state.deckPlaying && !isBusy()) return;
  state.followPlayback = false;
  els.followPill.hidden = false;
  els.followPill.textContent = isBusy() ? "▶ 最新の発話に追従" : "▶ 再生位置に追従";
}

els.followPill.addEventListener("click", () => {
  state.followPlayback = true;
  els.followPill.hidden = true;
  if (isBusy()) {
    const utts = (state.lastSession && state.lastSession.utterances) || [];
    if (utts.length) setFocusIndex(utts.length - 1, { silent: true });
    return;
  }
  followPlayhead();
});

els.playButton.addEventListener("click", toggleDeck);

// per-utterance clip fallback (used while the session audio is not ready)
function stopClip() {
  if (state.clipPlayer) {
    state.clipPlayer.ontimeupdate = null;
    state.clipPlayer.onended = null;
    state.clipPlayer.onerror = null;
    state.clipPlayer.pause();
    state.clipPlayer.src = "";
    state.clipPlayer = null;
  }
  if (state.clipUtteranceId) {
    const node = els.utteranceList.querySelector(`[data-id="${CSS.escape(state.clipUtteranceId)}"]`);
    if (node) {
      node.classList.remove("playing");
      node.querySelector(".clip-progress").style.width = "0%";
      node.querySelector(".play-button").textContent = "▶";
    }
    state.clipUtteranceId = null;
    els.focusCard.classList.remove("playing");
  }
}

function playUtterance(utt) {
  if (state.deckReady && !isBusy()) {
    setFocusIndex((state.lastSession.utterances || []).findIndex((u) => u.id === utt.id), { silent: true });
    playFrom(utt.start);
    return;
  }
  if (state.clipUtteranceId === utt.id) {
    stopClip();
    return;
  }
  stopClip();
  if (!utt.audio_url) {
    showToast("この発話の音声クリップはまだ生成されていません。", "warn");
    return;
  }
  const audio = new Audio(utt.audio_url);
  state.clipPlayer = audio;
  state.clipUtteranceId = utt.id;
  const nodeFor = () => els.utteranceList.querySelector(`[data-id="${CSS.escape(utt.id)}"]`);
  const node = nodeFor();
  if (node) {
    node.classList.add("playing");
    node.querySelector(".play-button").textContent = "❚❚";
  }
  els.focusCard.classList.add("playing");
  audio.ontimeupdate = () => {
    const target = nodeFor();
    if (!target || !audio.duration) return;
    target.querySelector(".clip-progress").style.width = `${(audio.currentTime / audio.duration) * 100}%`;
  };
  audio.onended = stopClip;
  audio.onerror = () => {
    stopClip();
    showToast("この発話の音声クリップをまだ再生できません。", "error");
  };
  audio.play().catch((err) => {
    stopClip();
    showToast(`音声を再生できません: ${err.message}`, "error");
  });
}

// ---------- focus view ----------

function setFocusIndex(index, { silent = false } = {}) {
  const session = state.lastSession;
  const utts = (session && session.utterances) || [];
  if (!utts.length) {
    state.focusIndex = -1;
    renderFocus(session || { utterances: [] });
    return;
  }
  state.focusIndex = Math.max(0, Math.min(utts.length - 1, index));
  if (!silent) breakFollow();
  renderFocus(session);
  if (state.view === "stream") {
    syncCurrentHighlights();
    const node = els.utteranceList.querySelector(".utterance.current");
    if (node) node.scrollIntoView({ block: "nearest" });
  }
  renderTimeline(session);
}

function renderFocus(session) {
  const utts = (session && session.utterances) || [];
  const index = state.focusIndex;
  const utt = index >= 0 ? utts[index] : null;
  if (!utt) {
    els.focusAvatar.textContent = "–";
    els.focusAvatar.style.background = "rgba(160,175,210,0.3)";
    els.focusSpeaker.textContent = "—";
    els.focusTime.textContent = "--:-- – --:--";
    els.focusConfidence.hidden = true;
    els.focusText.innerHTML = `<span class="placeholder">${
      session && session.mode === "file"
        ? "音声/動画ファイルを読み込むと、確定した発話がここへフォーカス表示されます。"
        : "発話が確定すると、ここにフォーカス表示されます。タイムラインまたは J / K で移動。"
    }</span>`;
    els.focusCounter.textContent = "0 / 0";
    els.focusPrev.textContent = "";
    els.focusNext.textContent = "";
    els.focusCard.style.setProperty("--speaker-color", "rgba(160,175,210,0.4)");
    return;
  }
  const color = speakerColor(utt.speaker_id);
  els.focusCard.style.setProperty("--speaker-color", color);
  els.focusAvatar.style.background = color;
  els.focusAvatar.textContent = speakerLabel(session, utt.speaker_id);
  els.focusSpeaker.style.color = color;
  els.focusSpeaker.textContent = speakerName(session, utt.speaker_id);
  els.focusTime.textContent = `${formatTime(utt.start)} – ${formatTime(utt.end)}`;
  if (utt.align_confidence != null) {
    const pct = Math.round(utt.align_confidence * 100);
    els.focusConfidence.textContent = utt.align_confidence < 0.5 ? `低信頼 ${pct}%` : `時刻一致 ${pct}%`;
    els.focusConfidence.classList.toggle("low", utt.align_confidence < 0.5);
    els.focusConfidence.hidden = false;
  } else {
    els.focusConfidence.textContent = utt.final ? "確定" : "仮";
    els.focusConfidence.classList.toggle("low", !utt.final);
    els.focusConfidence.hidden = false;
  }
  els.focusText.textContent = utt.text;
  els.focusCounter.textContent = `${index + 1} / ${utts.length}`;

  const prev = utts[index - 1];
  const next = utts[index + 1];
  els.focusPrev.textContent = prev ? `${speakerName(session, prev.speaker_id)}: ${prev.text}` : "";
  els.focusPrev.style.setProperty("--ghost-color", prev ? speakerColor(prev.speaker_id) : "transparent");
  els.focusNext.textContent = next ? `${speakerName(session, next.speaker_id)}: ${next.text}` : "";
  els.focusNext.style.setProperty("--ghost-color", next ? speakerColor(next.speaker_id) : "transparent");
}

els.focusPrevButton.addEventListener("click", () => setFocusIndex(state.focusIndex - 1));
els.focusNextButton.addEventListener("click", () => setFocusIndex(state.focusIndex + 1));
els.focusPrev.addEventListener("click", () => setFocusIndex(state.focusIndex - 1));
els.focusNext.addEventListener("click", () => setFocusIndex(state.focusIndex + 1));
els.focusPlayButton.addEventListener("click", () => {
  const utt = currentFocusUtterance();
  if (utt) playUtterance(utt);
});

function currentFocusUtterance() {
  const utts = (state.lastSession && state.lastSession.utterances) || [];
  return state.focusIndex >= 0 ? utts[state.focusIndex] : null;
}

// ---------- view switching ----------

function setView(view) {
  state.view = view;
  els.viewFocusButton.classList.toggle("active", view === "focus");
  els.viewStreamButton.classList.toggle("active", view === "stream");
  els.focusView.hidden = view !== "focus";
  els.streamView.hidden = view !== "stream";
  if (view === "stream" && state.lastSession) {
    renderStream(state.lastSession);
    syncCurrentHighlights();
    const node = els.utteranceList.querySelector(".utterance.current");
    if (node) node.scrollIntoView({ block: "center" });
  }
}

els.viewFocusButton.addEventListener("click", () => setView("focus"));
els.viewStreamButton.addEventListener("click", () => setView("stream"));

// ---------- stream view ----------

function renderStream(session) {
  const list = session.utterances || [];
  const feed = els.utteranceList;
  const nearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 90;
  const hadCards = Boolean(feed.querySelector(".utterance"));
  const previousCount = feed.querySelectorAll(".utterance").length;

  const currentIds = new Set(list.map((utt) => utt.id));
  for (const node of [...feed.children]) {
    if (node.classList.contains("empty-state") || !currentIds.has(node.dataset.id)) node.remove();
  }

  let previousNode = null;
  for (const utt of list) {
    let node = feed.querySelector(`[data-id="${CSS.escape(utt.id)}"]`);
    if (!node) {
      node = buildUtteranceNode(utt);
    }
    updateUtteranceNode(node, utt, session);
    const expected = previousNode ? previousNode.nextSibling : feed.firstChild;
    if (node !== expected) {
      feed.insertBefore(node, expected);
    }
    previousNode = node;
  }

  if (!list.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent =
      session.mode === "live"
        ? "録音中は逐次認識がライブデッキに流れ、Geminiが確定した発話はここへ積み上がります。"
        : "音声/動画ファイルを読み込むと、話者・時刻・証拠音声つきの発話カードがここへ出ます。";
    feed.appendChild(empty);
    return;
  }

  if (list.length > previousCount && hadCards && !nearBottom) {
    els.jumpLatest.hidden = false;
  } else if (nearBottom) {
    feed.scrollTop = feed.scrollHeight;
    els.jumpLatest.hidden = true;
  }
}

function buildUtteranceNode(utt) {
  const node = document.createElement("article");
  node.className = REDUCED_MOTION ? "utterance" : "utterance entering";
  node.dataset.id = utt.id;
  node.innerHTML = `
    <div class="utterance-avatar"></div>
    <div class="utterance-body">
      <div class="utterance-meta">
        <span class="speaker-name"></span>
        <span class="time"></span>
        <span class="finality"></span>
        <button class="play-button" title="この発話から再生">▶</button>
      </div>
      <div class="utterance-text"></div>
    </div>
    <div class="clip-progress"></div>
  `;
  node.addEventListener("animationend", () => node.classList.remove("entering"), { once: true });
  node.querySelector(".play-button").addEventListener("click", (event) => {
    event.stopPropagation();
    const latest = state.utteranceData.get(node.dataset.id);
    if (latest) playUtterance(latest);
  });
  node.addEventListener("click", () => {
    const session = state.lastSession;
    if (!session) return;
    const index = (session.utterances || []).findIndex((u) => u.id === node.dataset.id);
    if (index >= 0) setFocusIndex(index);
  });
  return node;
}

function updateUtteranceNode(node, utt, session) {
  node.style.setProperty("--speaker-color", speakerColor(utt.speaker_id));
  node.querySelector(".utterance-avatar").textContent = speakerLabel(session, utt.speaker_id);
  node.querySelector(".speaker-name").textContent = speakerName(session, utt.speaker_id);
  node.querySelector(".time").textContent = `${formatTime(utt.start)}-${formatTime(utt.end)}`;
  const finality = node.querySelector(".finality");
  if (utt.align_confidence != null && utt.align_confidence < 0.5) {
    finality.textContent = `低信頼 ${Math.round(utt.align_confidence * 100)}%`;
    finality.classList.add("tentative");
  } else {
    finality.textContent = utt.final ? "確定" : "仮";
    finality.classList.toggle("tentative", !utt.final);
  }
  node.querySelector(".utterance-text").textContent = utt.text;
  node.classList.toggle("playing", state.clipUtteranceId === utt.id);
}

function syncCurrentHighlights() {
  const session = state.lastSession;
  const utts = (session && session.utterances) || [];
  const currentId = state.focusIndex >= 0 && utts[state.focusIndex] ? utts[state.focusIndex].id : null;
  for (const node of els.utteranceList.querySelectorAll(".utterance")) {
    node.classList.toggle("current", node.dataset.id === currentId);
  }
}

els.jumpLatest.addEventListener("click", () => {
  els.utteranceList.scrollTo({ top: els.utteranceList.scrollHeight, behavior: REDUCED_MOTION ? "auto" : "smooth" });
  els.jumpLatest.hidden = true;
});

els.utteranceList.addEventListener("scroll", () => {
  const feed = els.utteranceList;
  if (feed.scrollHeight - feed.scrollTop - feed.clientHeight < 90) {
    els.jumpLatest.hidden = true;
  }
});

// ---------- dock panels ----------

function collectSpeakerMap(session) {
  const map = { ...(session.speakers || {}) };
  for (const utt of session.utterances || []) {
    const speakerId = utt.speaker_id || "SPEAKER_A";
    if (!map[speakerId]) {
      const label = speakerId.replace("SPEAKER_", "");
      map[speakerId] = { id: speakerId, label, name: label };
    }
  }
  return map;
}

function renderSpeakers(session) {
  const speakers = Object.values(collectSpeakerMap(session));
  const container = els.speakerList;
  const validIds = new Set(speakers.map((s) => s.id));
  for (const node of [...container.children]) {
    if (node.classList.contains("empty-state") || !validIds.has(node.dataset.id)) node.remove();
  }
  if (!speakers.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "話者分離後に A-H の話者が表示されます。";
    container.appendChild(empty);
    return;
  }
  for (const speaker of speakers) {
    let row = container.querySelector(`[data-id="${CSS.escape(speaker.id)}"]`);
    if (!row) {
      row = document.createElement("div");
      row.className = "speaker-row";
      row.dataset.id = speaker.id;
      const pill = document.createElement("span");
      pill.className = "speaker-pill";
      const input = document.createElement("input");
      input.setAttribute("aria-label", "話者名");
      input.addEventListener("change", () => updateSpeakerName(state.sessionId, speaker.id, input.value));
      row.append(pill, input);
      container.appendChild(row);
    }
    row.style.setProperty("--speaker-color", speakerColor(speaker.id));
    row.querySelector(".speaker-pill").textContent = speaker.label || speaker.id.replace("SPEAKER_", "");
    const input = row.querySelector("input");
    if (document.activeElement !== input) {
      input.value = speaker.name || speaker.label || "";
      if (speaker.suggested_name && speaker.suggested_name !== input.value) {
        input.placeholder = speaker.suggested_name;
        input.title = `候補: ${speaker.suggested_name}`;
      }
    }
  }
}

function renderLogs(logs) {
  els.logList.replaceChildren();
  if (!logs.length) {
    const div = document.createElement("div");
    div.textContent = "まだログはありません。";
    els.logList.appendChild(div);
    return;
  }
  for (const line of logs.slice(-40).reverse()) {
    const div = document.createElement("div");
    const match = line.match(/^([^ ]+) (.*)$/);
    if (match) {
      const time = document.createElement("span");
      time.className = "log-time";
      const date = new Date(match[1]);
      time.textContent = Number.isNaN(date.getTime()) ? match[1] : date.toLocaleTimeString("ja-JP", { hour12: false });
      div.append(time, match[2]);
    } else {
      div.textContent = line;
    }
    els.logList.appendChild(div);
  }
}

async function updateSpeakerName(sessionId, speakerId, name) {
  if (!sessionId) return;
  try {
    const res = await fetch(`/api/sessions/${sessionId}/speakers/${speakerId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    if (!res.ok) throw new Error(await res.text());
    showToast(`話者名を「${name.trim() || speakerId.replace("SPEAKER_", "")}」に更新しました。`, "ok", 2500);
  } catch (err) {
    showToast(`話者名を更新できませんでした: ${err.message}`, "error");
  }
  startPolling(sessionId);
}

function activateDockTab(name) {
  for (const tab of document.querySelectorAll(".dock-tab")) {
    tab.classList.toggle("active", tab.dataset.tab === name);
  }
  for (const panel of document.querySelectorAll(".dock-panel")) {
    panel.classList.toggle("active", panel.dataset.panel === name);
  }
}

for (const tab of document.querySelectorAll(".dock-tab")) {
  tab.addEventListener("click", () => activateDockTab(tab.dataset.tab));
}

// ---------- buttons / state machine ----------

function canAppendToLiveSession(session) {
  return Boolean(
    session &&
      session.mode === "live" &&
      (session.status === "created" || session.status === "done" || session.status === "recording")
  );
}

function updateButtons(session = state.lastSession) {
  const busy = isBusy();
  els.fileInput.disabled = busy;
  els.fileButton.classList.toggle("disabled", busy);
  els.fileButton.setAttribute("aria-disabled", String(busy));
  els.newSessionButton.disabled = busy;
  els.sessionsButton.disabled = busy;
  els.exportButton.disabled = busy || !(session && (session.status === "done" || session.status === "error"));
  els.playButton.disabled = busy || !state.deckReady;
  els.recordButton.classList.toggle("recording", state.recording);
  if (busy) {
    els.recordButton.disabled = true;
    els.recordLabel.textContent = state.recording ? "録音中" : "準備中…";
    return;
  }
  if (session && session.status === "processing") {
    els.recordButton.disabled = true;
    els.recordLabel.textContent = "処理中";
    return;
  }
  els.recordButton.disabled = false;
  const hasLiveAudio =
    session &&
    session.mode === "live" &&
    ((Number(session.duration) || 0) > 0 || (session.utterances || []).length || session.live_transcript);
  els.recordLabel.textContent = canAppendToLiveSession(session) && hasLiveAudio ? "追記録音" : "録音";
}

function resetToNewSession() {
  if (isBusy()) return;
  localStorage.removeItem(ACTIVE_LIVE_SESSION_KEY);
  clearPolling();
  stopClip();
  unloadDeck();
  state.sessionId = null;
  state.lastSession = null;
  state.waveform = [];
  state.queuedChunkCount = 0;
  state.lastUtteranceCount = 0;
  state.focusIndex = -1;
  state.followPlayback = true;
  state.timelineSignature = "";
  els.followPill.hidden = true;
  history.replaceState(null, "", location.pathname);
  setStatus("未開始");
  resetLiveRecognitionState({ hide: true });
  renderChunks([]);
  const blank = { id: "", mode: "live", utterances: [], speakers: {}, chunks: [], duration: 0 };
  const ctx = els.timelineCanvas.getContext("2d");
  ctx.clearRect(0, 0, els.timelineCanvas.width, els.timelineCanvas.height);
  renderFocus(blank);
  renderStream(blank);
  renderSpeakers(blank);
  renderLegend(blank);
  els.timeRuler.replaceChildren();
  renderLogs([]);
  setPanelText(els.summaryText, "", "要約は5分チャンク処理後に表示されます。");
  setPanelText(els.notesText, "", "最終校正メモは録音停止後に表示されます。");
  els.statDuration.textContent = "00:00:00.0";
  els.statChunks.textContent = "0/0";
  els.statSpeakers.textContent = "0";
  els.nextChunkChip.hidden = true;
  setStateBadge("idle");
  els.jumpLatest.hidden = true;
  drawWaveform();
  updateButtons(null);
}

// ---------- upload ----------

async function uploadFile(file) {
  if (isBusy()) return;
  localStorage.removeItem(ACTIVE_LIVE_SESSION_KEY);
  stopClip();
  unloadDeck();
  resetLiveRecognitionState({ hide: true });
  state.queuedChunkCount = 0;
  state.lastUtteranceCount = 0;
  state.focusIndex = -1;
  const form = new FormData();
  form.append("file", file);
  setStatus(`アップロード中: ${file.name}`);
  showToast(`「${file.name}」をアップロードしています…`, "info", 3000);
  const res = await fetch("/api/sessions/upload", { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  const session = await res.json();
  state.sessionId = session.id;
  state.lastSession = null;
  history.replaceState(null, "", `?session=${encodeURIComponent(session.id)}`);
  startPolling(session.id);
  showToast("アップロード完了。5分チャンクごとに文字起こしを開始します。", "ok");
}

// ---------- live recognition display (no-rollback partial) ----------

function normalizeForLiveDisplay(text) {
  return (text || "")
    .replace(/[０-９]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0xfee0))
    .replace(/[％]/g, "%")
    .replace(/パーセント/g, "%")
    .replace(/ミリグラム/g, "mg")
    .replace(/ミリリットル/g, "mL")
    .replace(/度[cCＣ]/g, "℃")
    .replace(/°\s*[cCＣ]/g, "℃")
    .replace(/ ?([、。]) ?/g, "$1")
    .replace(/([0-9])\s*\/\s*([0-9])/g, "$1/$2")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function resetLiveRecognitionState({ hide = false } = {}) {
  if (state.live && state.live.revealFrame) {
    cancelAnimationFrame(state.live.revealFrame);
  }
  state.live = {
    committedFinal: "",
    visiblePartial: "",
    rawPartial: "",
    targetDisplay: "",
    renderedDisplay: "",
    lastDisplay: "",
    revealIndex: 0,
    revealCarry: 0,
    revealLastTs: 0,
    revealFrame: null,
    partialCount: 0,
    finalCount: 0,
    listening: !hide,
  };
  els.liveMainText.innerHTML = '<span class="placeholder">録音を開始すると、ここに逐次認識が積み上がります。</span>';
  els.livePartialText.textContent = "";
  els.livePartialMeta.textContent = "";
  els.liveFinalText.textContent = "";
  els.liveLatencyLabel.textContent = "partial 0 / final 0";
  els.liveModeLabel.textContent = "listening";
  els.liveDeck.hidden = hide;
  els.liveDeck.classList.remove("recording");
  els.waveCanvas.hidden = hide;
  setStateBadge(hide ? "idle" : "recording");
}

function hydrateLiveRecognitionState(session) {
  const transcript = (session && session.live_transcript ? session.live_transcript : state.live.committedFinal || "").trim();
  if (!transcript) return;
  state.live.committedFinal = transcript;
  state.live.visiblePartial = "";
  state.live.rawPartial = "";
  state.live.finalCount = transcript.split(/\n+/).filter(Boolean).length;
  state.live.listening = false;
  // The live deck is a recording-time surface; archived sessions lead with the
  // authoritative Gemini utterances instead (live STT is non-authoritative).
  els.liveDeck.hidden = !(state.recording || state.starting || (session && session.status === "recording"));
  els.liveDeck.classList.remove("recording");
  if (session && session.status) {
    els.liveBadge.textContent = session.status === "recording" ? "live" : session.status;
    els.liveBadge.classList.toggle("muted", session.status !== "recording");
    els.liveModeLabel.textContent = session.status === "recording" ? "listening" : "archived";
  }
  els.waveCanvas.hidden = !state.recording;
  renderLiveDebug();
  renderLiveMain({ instant: true });
}

function loaderHtml(listening) {
  if (!listening) return "";
  return '<span class="loading-tail"><span></span><span></span><span></span><span></span><span></span></span>';
}

function renderLiveFrame(visibleText, targetText) {
  const listening = state.live.listening;
  const prevArr = Array.from(state.live.renderedDisplay || "");
  const currArr = Array.from(visibleText || "");
  const max = Math.min(prevArr.length, currArr.length);
  let prefix = 0;
  while (prefix < max && prevArr[prefix] === currArr[prefix]) prefix += 1;
  let suffix = 0;
  while (
    suffix < prevArr.length - prefix &&
    suffix < currArr.length - prefix &&
    prevArr[prevArr.length - 1 - suffix] === currArr[currArr.length - 1 - suffix]
  ) {
    suffix += 1;
  }
  const stablePart = currArr.slice(0, prefix).join("");
  const changedPart = currArr.slice(prefix, currArr.length - suffix).join("");
  const stableTail = suffix ? currArr.slice(currArr.length - suffix).join("") : "";
  const isRevision = prefix < prevArr.length && prefix < currArr.length;
  const changedHtml = changedPart
    ? isRevision
      ? `<span class="settle-chunk">${escapeHtml(changedPart)}</span>`
      : `<span class="typing-chunk">${escapeHtml(changedPart)}</span>`
    : "";
  els.liveMainText.innerHTML =
    escapeHtml(stablePart) + changedHtml + escapeHtml(stableTail) + loaderHtml(listening || textLength(targetText) > textLength(visibleText));
  state.live.renderedDisplay = visibleText;
  els.liveMainText.scrollTop = els.liveMainText.scrollHeight;
}

function startLiveRevealLoop() {
  if (state.live.revealFrame) return;
  state.live.revealLastTs = performance.now();
  const tick = (now) => {
    const targetLength = textLength(state.live.targetDisplay);
    if (state.live.revealIndex < targetLength) {
      const backlog = targetLength - state.live.revealIndex;
      const cps = backlog > 120 ? 24 : backlog > 60 ? 18 : 12;
      const dt = Math.min(80, Math.max(0, now - state.live.revealLastTs));
      state.live.revealCarry += (dt / 1000) * cps;
      const step = Math.floor(state.live.revealCarry);
      if (step >= 1) {
        state.live.revealCarry -= step;
        state.live.revealIndex = Math.min(targetLength, state.live.revealIndex + step);
        state.live.lastDisplay = sliceByChars(state.live.targetDisplay, state.live.revealIndex);
        renderLiveFrame(state.live.lastDisplay, state.live.targetDisplay);
      }
    }
    state.live.revealLastTs = now;
    if (state.live.revealIndex < textLength(state.live.targetDisplay)) {
      state.live.revealFrame = requestAnimationFrame(tick);
    } else {
      state.live.revealFrame = null;
      renderLiveFrame(state.live.targetDisplay, state.live.targetDisplay);
    }
  };
  state.live.revealFrame = requestAnimationFrame(tick);
}

function renderLiveMain({ instant = false } = {}) {
  const committed = state.live.committedFinal.trim();
  const draft = state.live.visiblePartial.trim();
  if (!committed && !draft) {
    els.liveMainText.innerHTML = `${loaderHtml(state.live.listening)}<span class="placeholder">音声入力を待っています。</span>`;
    state.live.targetDisplay = "";
    state.live.lastDisplay = "";
    state.live.renderedDisplay = "";
    state.live.revealIndex = 0;
    return;
  }
  const displayText = committed ? committed + (draft ? "\n" + draft : "") : draft;
  const normalized = normalizeForLiveDisplay(displayText);
  if (textLength(normalized) < state.live.revealIndex) {
    renderLiveFrame(state.live.lastDisplay, state.live.targetDisplay);
    return;
  }
  if (normalized === state.live.targetDisplay) {
    renderLiveFrame(state.live.lastDisplay || state.live.targetDisplay, state.live.targetDisplay);
    return;
  }
  state.live.targetDisplay = normalized;
  if (instant || REDUCED_MOTION) {
    state.live.revealIndex = textLength(state.live.targetDisplay);
    state.live.lastDisplay = state.live.targetDisplay;
    state.live.renderedDisplay = state.live.targetDisplay;
    renderLiveFrame(state.live.targetDisplay, state.live.targetDisplay);
    return;
  }
  if (!state.live.lastDisplay) {
    els.liveMainText.innerHTML = "";
  }
  if (state.live.revealIndex >= textLength(state.live.targetDisplay)) {
    state.live.revealIndex = textLength(state.live.targetDisplay);
    state.live.lastDisplay = state.live.targetDisplay;
    renderLiveFrame(state.live.targetDisplay, state.live.targetDisplay);
    return;
  }
  startLiveRevealLoop();
}

function renderLiveDebug() {
  els.livePartialText.textContent = state.live.rawPartial || "次のpartial待ち";
  els.liveFinalText.textContent = state.live.committedFinal || "まだfinal resultはありません。";
  els.liveLatencyLabel.textContent = `partial ${state.live.partialCount} / final ${state.live.finalCount}`;
}

function showLiveNotice(message, mode = "notice") {
  els.liveDeck.hidden = false;
  els.liveModeLabel.textContent = mode;
  els.livePartialMeta.textContent = message;
  if (mode === "reconnecting" || mode === "connection lost") {
    els.liveBadge.textContent = mode;
    els.liveBadge.classList.add("muted");
  }
}

function handleStreamingStt(data) {
  els.liveDeck.hidden = false;
  els.liveBadge.textContent = data.final ? "final stt" : "live stt";
  els.liveBadge.classList.remove("muted");
  els.liveModeLabel.textContent = data.final ? "finalized" : "listening";

  const incoming = (data.text || "").trim();
  if (!incoming) return;
  if (data.final) {
    state.live.finalCount += 1;
    state.live.committedFinal = state.live.committedFinal
      ? `${state.live.committedFinal}\n${incoming}`.trim()
      : incoming;
    state.live.visiblePartial = "";
    state.live.rawPartial = "";
    els.livePartialMeta.textContent = "final確定。partialをクリアしました。";
  } else {
    state.live.partialCount += 1;
    state.live.rawPartial = incoming;
    if (!state.live.visiblePartial || textLength(incoming) >= textLength(state.live.visiblePartial)) {
      state.live.visiblePartial = incoming;
      els.livePartialMeta.textContent = data.stability == null ? "短く戻らない形で本文へ反映中。" : `stability ${data.stability.toFixed(2)}`;
    } else {
      els.livePartialMeta.textContent = "生partialは短く戻りました。本文側は直前の長い文を保持しています。";
    }
  }
  renderLiveDebug();
  renderLiveMain();
}

// ---------- audio capture ----------

function downsampleTo16k(float32, inputRate) {
  if (inputRate === 16000) return float32;
  const ratio = inputRate / 16000;
  const length = Math.floor(float32.length / ratio);
  const result = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(Math.floor((i + 1) * ratio), float32.length);
    let sum = 0;
    for (let j = start; j < end; j += 1) sum += float32[j];
    result[i] = sum / Math.max(1, end - start);
  }
  return result;
}

function floatTo16BitPCM(float32) {
  const buffer = new ArrayBuffer(float32.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < float32.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, float32[i]));
    view.setInt16(i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return buffer;
}

function updateWaveform(float32) {
  let sum = 0;
  for (let i = 0; i < float32.length; i += 1) sum += Math.abs(float32[i]);
  state.waveform.push(Math.min(1, (sum / Math.max(1, float32.length)) * 6));
  if (state.waveform.length > 240) state.waveform.shift();
  if (!state.waveFrame) {
    state.waveFrame = requestAnimationFrame(() => {
      state.waveFrame = null;
      drawWaveform();
    });
  }
}

function drawWaveform() {
  const canvas = els.waveCanvas;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "rgba(0, 0, 0, 0.28)";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(160, 175, 210, 0.18)";
  ctx.setLineDash([4, 7]);
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();
  ctx.setLineDash([]);
  if (!state.waveform.length) return;
  const slots = 240;
  const gap = 3;
  const barWidth = Math.max(2, width / slots - gap);
  const gradient = ctx.createLinearGradient(0, 0, width, 0);
  gradient.addColorStop(0, "#22d3ee");
  gradient.addColorStop(0.55, "#818cf8");
  gradient.addColorStop(1, "#a78bfa");
  ctx.fillStyle = gradient;
  const offset = slots - state.waveform.length;
  state.waveform.forEach((v, i) => {
    const x = (offset + i) * (barWidth + gap);
    const barHeight = Math.max(3, v * height * 0.9);
    ctx.globalAlpha = 0.35 + 0.65 * (i / state.waveform.length);
    ctx.fillRect(x, (height - barHeight) / 2, barWidth, barHeight);
  });
  ctx.globalAlpha = 1;
}

// ---------- recording duration ticker ----------

function startRecordingTicker() {
  stopRecordingTicker();
  state.recTicker = setInterval(() => {
    if (!state.recording) return;
    const local = state.recBaseDuration + state.recBytesSent / BYTES_PER_SECOND;
    const serverKnown = (state.lastSession && Number(state.lastSession.duration)) || 0;
    const duration = Math.max(local, serverKnown);
    els.statDuration.textContent = formatTime(duration);
    renderNextChunkCountdown(duration);
  }, 100);
}

function stopRecordingTicker() {
  if (state.recTicker) {
    clearInterval(state.recTicker);
    state.recTicker = null;
  }
}

// ---------- recording ----------

async function startRecording() {
  if (isBusy()) return;
  state.starting = true;
  state.recordingAttempt += 1;
  const attempt = state.recordingAttempt;
  els.recordButton.disabled = true;
  updateButtons(state.lastSession);
  try {
    const currentSession = await getCurrentSession();
    const append = canAppendToLiveSession(currentSession);
    const session = append ? currentSession : await createLiveSession();
    if (attempt !== state.recordingAttempt) return;
    state.sessionId = session.id;
    if (session.mode === "live") {
      localStorage.setItem(ACTIVE_LIVE_SESSION_KEY, session.id);
    }
    state.intentionalStop = false;
    state.recBaseDuration = append ? Number(session.duration) || 0 : 0;
    state.recBytesSent = 0;
    state.queuedChunkCount = (session.chunks || []).length;
    if (!append) {
      state.lastSession = null;
      state.lastUtteranceCount = 0;
      state.focusIndex = -1;
    }
    state.followPlayback = true;
    els.followPill.hidden = true;
    unloadDeck();
    history.replaceState(null, "", `?session=${encodeURIComponent(session.id)}`);
    if (append) {
      hydrateLiveRecognitionState(session);
      els.liveDeck.hidden = false;
      els.livePartialMeta.textContent = `既存録音 ${formatTime(session.duration || 0)} の末尾へ追記します。`;
    } else {
      resetLiveRecognitionState({ hide: false });
    }
    startPolling(session.id);
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (attempt !== state.recordingAttempt || state.sessionId !== session.id) {
        await releaseRecordingHardware();
        return;
      }
      state.audioContext = new AudioContext();
      state.source = state.audioContext.createMediaStreamSource(state.stream);
      state.processor = state.audioContext.createScriptProcessor(4096, 1, 1);
      state.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live/${session.id}`);
      state.ws.binaryType = "arraybuffer";
    } catch (err) {
      await releaseRecordingHardware();
      updateButtons(session);
      throw err;
    }
    const liveSocket = state.ws;
    liveSocket.onmessage = (event) => {
      if (state.ws !== liveSocket) return;
      let data;
      try {
        data = JSON.parse(event.data);
      } catch {
        return;
      }
      if (data.type === "stt") {
        handleStreamingStt(data);
      } else if (data.type === "log") {
        const message = data.message || "";
        showLiveNotice(message, message.includes("restarted") ? "reconnecting" : "notice");
        renderLiveMain();
      } else if (data.type === "chunk_queued") {
        state.queuedChunkCount = Math.max(state.queuedChunkCount, (data.index || 0) + 1);
        showToast(`5分チャンク #${(data.index || 0) + 1} をGeminiに送りました。数分で確定発話が届きます。`, "info", 5000);
      } else if (data.type === "processing") {
        els.liveModeLabel.textContent = "processing";
        state.live.listening = false;
        renderLiveMain();
      } else if (data.type === "error") {
        showToast(data.message || "録音セッションでエラーが発生しました。", "error");
      }
    };
    let liveSocketOpenSettled = false;
    let rejectLiveSocketOpen = null;
    liveSocket.onerror = () => {
      if (state.ws !== liveSocket) return;
      showLiveNotice("WebSocket接続でエラーが発生しました。録音データの送信状態を確認しています。", "connection lost");
      if (!liveSocketOpenSettled && rejectLiveSocketOpen) {
        rejectLiveSocketOpen(new Error("WebSocket接続を開始できませんでした。"));
      }
    };
    liveSocket.onclose = () => {
      if (state.ws !== liveSocket) return;
      state.ws = null;
      if (!state.recording || state.intentionalStop) return;
      state.recording = false;
      state.live.listening = false;
      stopRecordingTicker();
      releaseRecordingHardware();
      updateButtons(state.lastSession);
      els.stopButton.disabled = true;
      els.waveCanvas.hidden = true;
      els.liveDeck.classList.remove("recording");
      showLiveNotice("WebSocket接続が途中で切れました。ここまでの録音は保存済みです。", "connection lost");
      showToast("接続が切れました。ここまでの録音は保存済みです。「追記録音」で続きから再開できます。", "warn", 8000);
      renderLiveMain();
    };
    try {
      await new Promise((resolve, reject) => {
        rejectLiveSocketOpen = reject;
        const timer = setTimeout(() => {
          if (!liveSocketOpenSettled) reject(new Error("WebSocket接続がタイムアウトしました。"));
        }, 10000);
        liveSocket.onopen = () => {
          liveSocketOpenSettled = true;
          clearTimeout(timer);
          resolve();
        };
      });
    } catch (err) {
      liveSocketOpenSettled = true;
      try {
        liveSocket.close();
      } catch {
        // The browser may already have closed the socket.
      }
      await releaseRecordingHardware();
      if (state.ws === liveSocket) state.ws = null;
      updateButtons(session);
      throw err;
    }
    if (state.ws !== liveSocket || liveSocket.readyState !== WebSocket.OPEN) {
      await releaseRecordingHardware();
      throw new Error("WebSocket接続が録音開始前に閉じられました。もう一度お試しください。");
    }
    state.processor.onaudioprocess = (event) => {
      if (!state.recording || state.ws !== liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
      const input = event.inputBuffer.getChannelData(0);
      updateWaveform(input);
      const downsampled = downsampleTo16k(input, state.audioContext.sampleRate);
      const payload = floatTo16BitPCM(downsampled);
      liveSocket.send(payload);
      state.recBytesSent += payload.byteLength;
    };
    state.source.connect(state.processor);
    state.processor.connect(state.audioContext.destination);
    state.recording = true;
    state.live.listening = true;
    startRecordingTicker();
    els.stopButton.disabled = false;
    els.waveCanvas.hidden = false;
    els.liveDeck.classList.add("recording");
    els.liveBadge.textContent = "recording";
    els.liveBadge.classList.remove("muted");
    els.liveModeLabel.textContent = "listening";
    setStateBadge("recording");
    renderLiveMain();
  } finally {
    state.starting = false;
    updateButtons(state.lastSession);
  }
}

async function createLiveSession() {
  const res = await fetch("/api/sessions/live", { method: "POST" });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

async function releaseRecordingHardware() {
  if (state.processor) {
    state.processor.onaudioprocess = null;
    try {
      state.processor.disconnect();
    } catch {
      // Already disconnected.
    }
  }
  if (state.source) {
    try {
      state.source.disconnect();
    } catch {
      // Already disconnected.
    }
  }
  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.enabled = false;
      track.stop();
    }
  }
  if (state.audioContext && state.audioContext.state !== "closed") {
    try {
      await state.audioContext.close();
    } catch {
      // The context may already be closing when the browser tears down capture.
    }
  }
  state.processor = null;
  state.source = null;
  state.stream = null;
  state.audioContext = null;
}

function closeLiveSocketAfterStop(ws) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const close = () => {
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CLOSING) {
      ws.close();
    }
  };
  setTimeout(close, ws.bufferedAmount === 0 ? 5000 : 7000);
}

async function stopRecording() {
  state.intentionalStop = true;
  state.recording = false;
  if (state.live) state.live.listening = false;
  stopRecordingTicker();
  const ws = state.ws;
  if (ws && ws.readyState === WebSocket.OPEN) {
    try {
      ws.send(JSON.stringify({ type: "stop" }));
    } catch {
      // Closing the socket below still lets the backend finalize what it received.
    }
    closeLiveSocketAfterStop(ws);
  }
  await releaseRecordingHardware();
  if (state.ws === ws) state.ws = null;
  updateButtons(state.lastSession);
  els.stopButton.disabled = true;
  els.liveBadge.textContent = "processing";
  els.liveModeLabel.textContent = "processing";
  els.waveCanvas.hidden = true;
  els.liveDeck.classList.remove("recording");
  setStateBadge("processing");
  renderLiveMain();
}

// ---------- export / copy ----------

async function exportCurrentSession() {
  if (!state.sessionId) return;
  const res = await fetch(`/api/sessions/${state.sessionId}/export`, { method: "POST" });
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();
  showToast(`JSONを書き出しました: ${data.path || "outputs"}`, "ok", 6000);
}

async function copyTranscript() {
  const session = state.lastSession;
  const utterances = (session && session.utterances) || [];
  if (!utterances.length) {
    showToast("コピーできる確定発話がまだありません。", "warn");
    return;
  }
  const lines = utterances.map(
    (utt) => `[${formatTime(utt.start)}-${formatTime(utt.end)}] ${speakerName(session, utt.speaker_id)}: ${utt.text}`
  );
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    showToast(`${utterances.length}件の発話をコピーしました。`, "ok", 2500);
  } catch (err) {
    showToast(`コピーできませんでした: ${err.message}`, "error");
  }
}

// ---------- sessions drawer ----------

function closeSessionsDrawer() {
  els.sessionsDrawer.hidden = true;
}

async function openSessionsDrawer() {
  els.sessionsDrawer.hidden = false;
  els.sessionsList.replaceChildren();
  const loading = document.createElement("div");
  loading.className = "empty-state";
  loading.textContent = "読み込み中…";
  els.sessionsList.appendChild(loading);
  let sessions = [];
  try {
    const res = await fetch("/api/sessions");
    if (res.ok) sessions = await res.json();
  } catch {
    // fall through to empty state
  }
  if (els.sessionsDrawer.hidden) return;
  els.sessionsList.replaceChildren();
  if (!sessions.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "セッションはまだありません。";
    els.sessionsList.appendChild(empty);
    return;
  }
  sessions.sort((a, b) => String(b.updated_at || "").localeCompare(String(a.updated_at || "")));
  for (const session of sessions) {
    const item = document.createElement("button");
    item.className = "session-item";
    item.classList.toggle("current", session.id === state.sessionId);
    const icon = document.createElement("span");
    icon.className = "mode-icon";
    icon.textContent = session.mode === "live" ? "🎙" : "📄";
    const meta = document.createElement("span");
    meta.className = "session-meta";
    const title = document.createElement("span");
    title.className = "session-title";
    title.textContent = `${session.id} ・ ${(session.utterances || []).length}発話`;
    const sub = document.createElement("span");
    sub.className = "session-sub";
    const updated = session.updated_at ? new Date(session.updated_at) : null;
    const updatedText = updated && !Number.isNaN(updated.getTime())
      ? updated.toLocaleString("ja-JP", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })
      : "";
    sub.textContent = `${formatTime(session.duration || 0)}${updatedText ? ` ・ ${updatedText}` : ""}`;
    meta.append(title, sub);
    const badge = document.createElement("span");
    badge.className = `session-state ${session.status}`;
    badge.textContent = session.status;
    item.append(icon, meta, badge);
    item.addEventListener("click", () => {
      if (isBusy()) {
        showToast("録音中はセッションを切り替えられません。", "warn");
        return;
      }
      closeSessionsDrawer();
      openSession(session);
    });
    els.sessionsList.appendChild(item);
  }
}

function openSession(session) {
  clearPolling();
  stopClip();
  unloadDeck();
  state.sessionId = session.id;
  state.lastSession = null;
  state.queuedChunkCount = 0;
  state.lastUtteranceCount = 0;
  state.focusIndex = -1;
  state.followPlayback = true;
  state.timelineSignature = "";
  els.followPill.hidden = true;
  resetLiveRecognitionState({ hide: true });
  history.replaceState(null, "", `?session=${encodeURIComponent(session.id)}`);
  if (session.mode === "live") {
    localStorage.setItem(ACTIVE_LIVE_SESSION_KEY, session.id);
  } else {
    localStorage.removeItem(ACTIVE_LIVE_SESSION_KEY);
  }
  startPolling(session.id);
}

// ---------- command palette ----------

function paletteCommands() {
  const session = state.lastSession;
  const commands = [];
  if (!isBusy() && !els.recordButton.disabled) {
    commands.push({ icon: "●", label: els.recordLabel.textContent === "追記録音" ? "追記録音を開始" : "録音を開始", hint: "R", run: () => els.recordButton.click() });
  }
  if (!els.stopButton.disabled) {
    commands.push({ icon: "■", label: "録音を停止", hint: "S", run: () => els.stopButton.click() });
  }
  if (state.deckReady && !isBusy()) {
    commands.push({ icon: "▶", label: deck.paused ? "セッション音声を再生" : "再生を一時停止", hint: "Space", run: toggleDeck });
  }
  commands.push({ icon: "◉", label: "フォーカスビューへ切替", hint: "V", run: () => setView("focus") });
  commands.push({ icon: "☰", label: "ストリームビューへ切替", hint: "V", run: () => setView("stream") });
  commands.push({ icon: "⧉", label: "文字起こし全文をコピー", run: copyTranscript });
  if (!els.exportButton.disabled) {
    commands.push({ icon: "⭳", label: "JSONを書き出し", hint: "E", run: () => els.exportButton.click() });
  }
  if (!isBusy()) {
    commands.push({ icon: "⤒", label: "音声/動画ファイルを開く", run: () => els.fileInput.click() });
    commands.push({ icon: "☷", label: "セッション履歴を開く", run: openSessionsDrawer });
    commands.push({ icon: "＋", label: "新規セッション", hint: "N", run: resetToNewSession });
  }
  commands.push({ icon: "要", label: "要約タブ", run: () => activateDockTab("summary") });
  commands.push({ icon: "話", label: "話者タブ", run: () => activateDockTab("speakers") });
  commands.push({ icon: "註", label: "Notesタブ", run: () => activateDockTab("notes") });
  commands.push({ icon: "凡", label: "Logsタブ", run: () => activateDockTab("logs") });
  for (const chunk of (session && session.chunks) || []) {
    if (chunk.status === "error") {
      commands.push({
        icon: "↻",
        label: `エラーチャンク #${chunk.index + 1} を再処理`,
        run: () => retryChunk(chunk.index),
      });
    }
  }
  return commands;
}

function fuzzyScore(query, label) {
  if (!query) return 1;
  const q = query.toLowerCase();
  const l = label.toLowerCase();
  if (l.includes(q)) return 100 - l.indexOf(q);
  let qi = 0;
  let score = 0;
  let streak = 0;
  for (const ch of l) {
    if (qi < q.length && ch === q[qi]) {
      qi += 1;
      streak += 1;
      score += streak * 2;
    } else {
      streak = 0;
    }
  }
  return qi === q.length ? score : -1;
}

function renderPalette(query) {
  const session = state.lastSession;
  const items = [];
  const commands = paletteCommands()
    .map((cmd) => ({ ...cmd, score: fuzzyScore(query, cmd.label) }))
    .filter((cmd) => cmd.score >= 0)
    .sort((a, b) => b.score - a.score);
  for (const cmd of commands) items.push({ type: "command", ...cmd });

  if (query.trim().length >= 1 && session) {
    const q = query.trim().toLowerCase();
    const utts = session.utterances || [];
    let count = 0;
    for (let i = 0; i < utts.length && count < 20; i += 1) {
      const utt = utts[i];
      if ((utt.text || "").toLowerCase().includes(q) || speakerName(session, utt.speaker_id).toLowerCase().includes(q)) {
        items.push({ type: "utterance", index: i, utt });
        count += 1;
      }
    }
  }

  state.paletteItems = items;
  state.paletteIndex = Math.min(state.paletteIndex, Math.max(0, items.length - 1));
  const container = els.paletteResults;
  container.replaceChildren();
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "palette-group";
    empty.textContent = "一致する結果がありません";
    container.appendChild(empty);
    return;
  }
  let lastType = null;
  items.forEach((item, i) => {
    if (item.type !== lastType) {
      const group = document.createElement("div");
      group.className = "palette-group";
      group.textContent = item.type === "command" ? "コマンド" : "発話を検索";
      container.appendChild(group);
      lastType = item.type;
    }
    const node = document.createElement("button");
    node.className = "palette-item";
    node.classList.toggle("selected", i === state.paletteIndex);
    if (item.type === "command") {
      node.innerHTML = `<span class="p-icon"></span><span class="p-label"></span>${item.hint ? '<span class="p-hint"></span>' : ""}`;
      node.querySelector(".p-icon").textContent = item.icon;
      node.querySelector(".p-label").textContent = item.label;
      if (item.hint) node.querySelector(".p-hint").textContent = item.hint;
    } else {
      node.innerHTML = `<span class="p-icon">「</span><span class="p-label"></span><span class="p-time"></span>`;
      node.querySelector(".p-label").textContent = `${speakerName(state.lastSession, item.utt.speaker_id)}: ${item.utt.text}`;
      node.querySelector(".p-time").textContent = formatShortTime(item.utt.start);
    }
    node.addEventListener("click", () => runPaletteItem(item));
    container.appendChild(node);
  });
}

function runPaletteItem(item) {
  els.palette.close();
  if (!item) return;
  if (item.type === "command") {
    item.run();
  } else {
    setView("focus");
    // the list may have been re-ordered by polling since the palette rendered
    const utts = (state.lastSession && state.lastSession.utterances) || [];
    const liveIndex = utts.findIndex((u) => u.id === item.utt.id);
    setFocusIndex(liveIndex >= 0 ? liveIndex : item.index);
    if (state.deckReady && !isBusy()) {
      deck.currentTime = item.utt.start;
      updatePlayhead();
    }
  }
}

function openPalette(prefill = "") {
  if (els.palette.open) return;
  state.paletteIndex = 0;
  els.paletteInput.value = prefill;
  els.palette.showModal();
  renderPalette(prefill);
  els.paletteInput.focus();
}

els.paletteButton.addEventListener("click", () => openPalette());

els.paletteInput.addEventListener("input", () => {
  state.paletteIndex = 0;
  renderPalette(els.paletteInput.value);
});

els.paletteInput.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const delta = event.key === "ArrowDown" ? 1 : -1;
    const count = state.paletteItems.length;
    if (!count) return;
    state.paletteIndex = (state.paletteIndex + delta + count) % count;
    renderPalette(els.paletteInput.value);
    const selected = els.paletteResults.querySelector(".palette-item.selected");
    if (selected) selected.scrollIntoView({ block: "nearest" });
  } else if (event.key === "Enter") {
    event.preventDefault();
    runPaletteItem(state.paletteItems[state.paletteIndex]);
  }
});

// ---------- drag & drop upload ----------

let dragDepth = 0;

function hasFileDrag(event) {
  return Boolean(event.dataTransfer && [...(event.dataTransfer.types || [])].includes("Files"));
}

window.addEventListener("dragenter", (event) => {
  if (!hasFileDrag(event) || isBusy()) return;
  event.preventDefault();
  dragDepth += 1;
  els.dropOverlay.hidden = false;
});

window.addEventListener("dragover", (event) => {
  if (!hasFileDrag(event)) return;
  event.preventDefault();
});

window.addEventListener("dragleave", (event) => {
  if (!hasFileDrag(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) els.dropOverlay.hidden = true;
});

window.addEventListener("drop", (event) => {
  if (!hasFileDrag(event)) return;
  event.preventDefault();
  dragDepth = 0;
  els.dropOverlay.hidden = true;
  if (isBusy()) return;
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (file) {
    uploadFile(file).catch((err) => {
      setStatus(`error: ${err.message}`);
      showToast(`アップロードに失敗しました: ${err.message}`, "error");
    });
  }
});

// ---------- cursor effects ----------

const glowPanels = [els.commandbar, els.dock, els.transport, document.getElementById("stagePanel")];

if (!REDUCED_MOTION) {
  let pointerFrame = null;
  let lastPointer = null;
  window.addEventListener("pointermove", (event) => {
    lastPointer = event;
    if (pointerFrame) return;
    pointerFrame = requestAnimationFrame(() => {
      pointerFrame = null;
      if (!lastPointer) return;
      const { clientX, clientY } = lastPointer;
      document.documentElement.style.setProperty("--cx", `${clientX}px`);
      document.documentElement.style.setProperty("--cy", `${clientY}px`);
      for (const panel of glowPanels) {
        if (!panel) continue;
        const rect = panel.getBoundingClientRect();
        panel.style.setProperty("--mx", `${clientX - rect.left}px`);
        panel.style.setProperty("--my", `${clientY - rect.top}px`);
      }
    });
  });

  for (const button of document.querySelectorAll(".magnetic")) {
    button.addEventListener("pointermove", (event) => {
      const rect = button.getBoundingClientRect();
      const dx = event.clientX - rect.left - rect.width / 2;
      const dy = event.clientY - rect.top - rect.height / 2;
      button.style.transform = `translate(${dx * 0.22}px, ${dy * 0.22}px)`;
    });
    button.addEventListener("pointerleave", () => {
      button.style.transform = "";
    });
  }
}

// ---------- event wiring ----------

els.fileInput.addEventListener("change", (event) => {
  const file = event.target.files && event.target.files[0];
  if (file) {
    uploadFile(file)
      .catch((err) => {
        setStatus(`error: ${err.message}`);
        showToast(`アップロードに失敗しました: ${err.message}`, "error");
      })
      .finally(() => {
        event.target.value = "";
      });
  }
});

els.recordButton.addEventListener("click", () => {
  startRecording().catch((err) => {
    setStatus(`error: ${err.message}`);
    showToast(`録音を開始できませんでした: ${err.message}`, "error");
    if (state.recording || state.ws || state.stream) {
      stopRecording();
    } else {
      stopRecordingTicker();
      updateButtons(state.lastSession);
      els.stopButton.disabled = true;
      els.liveBadge.textContent = "idle";
      els.liveBadge.classList.add("muted");
      els.liveModeLabel.textContent = "listening";
      els.waveCanvas.hidden = true;
      els.liveDeck.classList.remove("recording");
      if (state.live) state.live.listening = false;
      renderLiveMain();
    }
  });
});

els.stopButton.addEventListener("click", () => {
  stopRecording().catch((err) => {
    setStatus(`error: ${err.message}`);
    showToast(`停止処理でエラー: ${err.message}`, "error");
  });
});

els.newSessionButton.addEventListener("click", resetToNewSession);

els.exportButton.addEventListener("click", () => {
  exportCurrentSession().catch((err) => {
    setStatus(`error: ${err.message}`);
    showToast(`書き出しに失敗しました: ${err.message}`, "error");
  });
});

els.sessionsButton.addEventListener("click", () => {
  openSessionsDrawer().catch(() => {});
});

for (const closer of els.sessionsDrawer.querySelectorAll("[data-close]")) {
  closer.addEventListener("click", closeSessionsDrawer);
}

els.copyButton.addEventListener("click", copyTranscript);

document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (els.palette.open) {
      els.palette.close();
    } else {
      openPalette();
    }
    return;
  }
  if (els.palette.open) return; // dialog handles its own keys
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const target = event.target;
  if (target instanceof Element && target.closest("input, textarea, select, [contenteditable]")) {
    if (event.key === "Escape") target.blur();
    return;
  }
  if (event.key === "Escape") {
    if (!els.sessionsDrawer.hidden) closeSessionsDrawer();
    return;
  }
  if (!els.sessionsDrawer.hidden) return; // drawer open: only Escape works
  if (event.key === "/") {
    event.preventDefault();
    openPalette();
    return;
  }
  if (event.key === " ") {
    if (state.deckReady && !isBusy()) {
      event.preventDefault();
      toggleDeck();
    }
    return;
  }
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    if (state.view === "focus" && state.focusIndex >= 0) {
      event.preventDefault();
      setFocusIndex(state.focusIndex + (event.key === "ArrowDown" ? 1 : -1));
    }
    return;
  }
  const key = event.key.toLowerCase();
  if (key === "j") {
    setFocusIndex(state.focusIndex + 1);
  } else if (key === "k") {
    setFocusIndex(state.focusIndex - 1);
  } else if (key === "v") {
    setView(state.view === "focus" ? "stream" : "focus");
  } else if (key === "r" && !els.recordButton.disabled) {
    els.recordButton.click();
  } else if (key === "s" && !els.stopButton.disabled) {
    els.stopButton.click();
  } else if (key === "n" && !els.newSessionButton.disabled) {
    els.newSessionButton.click();
  } else if (key === "e" && !els.exportButton.disabled) {
    els.exportButton.click();
  }
});

window.addEventListener("beforeunload", () => {
  if (state.recording) stopRecording();
});

// ---------- initial restore ----------

function isRestorableLiveSession(session) {
  if (!session || session.mode !== "live") return false;
  if (!["created", "recording", "done"].includes(session.status)) return false;
  return Boolean(
    (Number(session.duration) || 0) > 0 ||
      (session.live_transcript || "").trim() ||
      (session.utterances || []).length ||
      (session.chunks || []).length
  );
}

async function loadInitialSession(sessionId, { updateUrl = true } = {}) {
  state.sessionId = sessionId;
  if (updateUrl) history.replaceState(null, "", `?session=${encodeURIComponent(sessionId)}`);
  const session = await getCurrentSession();
  if (session && session.mode === "live") {
    localStorage.setItem(ACTIVE_LIVE_SESSION_KEY, session.id);
    hydrateLiveRecognitionState(session);
  }
  startPolling(sessionId);
}

async function restoreInitialSession() {
  const initialSession = new URLSearchParams(location.search).get("session");
  if (initialSession) {
    await loadInitialSession(initialSession, { updateUrl: false });
    return;
  }
  const storedSessionId = localStorage.getItem(ACTIVE_LIVE_SESSION_KEY);
  if (storedSessionId) {
    const res = await fetch(`/api/sessions/${storedSessionId}`);
    if (res.ok) {
      const session = await res.json();
      state.lastSession = session;
      if (isRestorableLiveSession(session)) {
        await loadInitialSession(session.id);
        return;
      }
    }
  }
  const res = await fetch("/api/sessions");
  if (res.ok) {
    const sessions = await res.json();
    const recording = sessions.find(
      (session) => session.mode === "live" && session.status === "recording" && isRestorableLiveSession(session)
    );
    const restorable = recording || sessions.find(isRestorableLiveSession);
    if (restorable) {
      state.lastSession = restorable;
      await loadInitialSession(restorable.id);
      return;
    }
  }
  resetToNewSession();
}

resetLiveRecognitionState({ hide: true });
drawWaveform();
setView("stream");
restoreInitialSession().catch((err) => {
  setStatus(`error: ${err.message}`);
  resetToNewSession();
});
