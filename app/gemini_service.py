from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import Settings
from .models import Utterance
from .diarization import normalize_speaker_id
from .text_alignment import collapse_degenerate_repetition


TRANSCRIBE_PROMPT = """あなたは日本語音声の高精度文字起こしエンジンです。
入力音声を、意味のまとまりごとの発話に分けて文字起こししてください。

制約:
- 出力はJSONのみ。
- 余計な説明、Markdown、コードフェンスは禁止。
- 医療・固有名詞・数字・日時は聞き取れない場合に補完しない。
- start/end はこのチャンク先頭からの秒数。推定でよいが、発話順と長さに合うようにする。
- speaker は声質・発話交替・呼称から同じ人物に一貫したIDを付ける。最大8名まで、SPEAKER_A から SPEAKER_H を使う。
- 話者名を推測しすぎない。人物名が不明でも speaker は null にせず、最も近い SPEAKER_A-H を入れる。
- text は自然な日本語に整える。ただし意味を変えない。
- 同じ語や相槌が実際以上に繰り返して聞こえても、聞こえた回数だけ書く。決して同一文字列を機械的に繰り返し続けない。
- 無音や聞き取れない区間はスキップする。埋め合わせの文章を生成しない。

JSON形式:
{
  "utterances": [
    {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_A", "text": "..."}
  ],
  "notes": ["不確実な点があれば短く"]
}
"""

CONTEXT_PROMPT = """参考情報（このチャンクの直前の会話の末尾。文体・話者の一貫性の参考にする。再文字起こしはしない）:
{context_tail}

これまでに登場した話者ID（同一人物には同じIDを使う）: {speaker_hints}
"""


RUNNING_SUMMARY_PROMPT = """以下は会話の確定文字起こしです。
現時点までの要約を日本語で更新してください。重要な決定、未解決事項、人物ごとの発言傾向を短く保持してください。
出力は本文のみ。
"""


FINAL_REVIEW_PROMPT = """以下は録音全体の確定文字起こしです。
文脈全体を見て、日本語として不自然な語、明らかな聞き間違い、固有名詞の揺れを自然に修正してください。
意味を変える大胆な補完は避けてください。

出力はJSONのみ:
{
  "utterances": [
    {"id": "元のid", "speaker": "SPEAKER_A", "text": "修正後テキスト"}
  ],
  "speaker_names": {"SPEAKER_A": "文脈から提案する表示名"},
  "summary": "最終要約",
  "notes": "修正方針や不確実な点"
}

speaker は、文脈上かなり自然な場合のみ修正してください。最大8名まで SPEAKER_A-H を使えます。
"""


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


class GeminiService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except Exception as exc:
            raise RuntimeError("google-genai is not installed") from exc
        self._client = genai.Client(
            vertexai=True,
            project=self.settings.google_cloud_project,
            location=self.settings.google_cloud_location,
        )
        return self._client

    def transcribe_chunk(
        self,
        audio_path: Path,
        chunk_start: float,
        chunk_index: int,
        context_tail: str = "",
        speaker_hints: list[str] | None = None,
    ) -> tuple[list[Utterance], str, list[str]]:
        if self.settings.allow_mock_gemini:
            utterance = Utterance(
                id=f"utt-{chunk_index:04d}-000",
                start=chunk_start,
                end=chunk_start + 3,
                text=f"モック文字起こしです。チャンク {chunk_index + 1} のGemini結果がここに入ります。",
                chunk_index=chunk_index,
            )
            return [utterance], utterance.text, ["ALLOW_MOCK_GEMINI=true"]

        try:
            from google.genai import types
        except Exception as exc:
            raise RuntimeError("google-genai types are unavailable") from exc

        client = self._get_client()
        audio_bytes = audio_path.read_bytes()
        part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
        config_kwargs: dict[str, Any] = {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        }
        if self.settings.gemini_frequency_penalty:
            config_kwargs["frequency_penalty"] = self.settings.gemini_frequency_penalty
        try:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.settings.gemini_thinking_budget
            )
        except Exception:
            pass
        prompt = TRANSCRIBE_PROMPT
        if context_tail or speaker_hints:
            prompt += "\n" + CONTEXT_PROMPT.format(
                context_tail=(context_tail or "（なし）")[-600:],
                speaker_hints=", ".join(speaker_hints or []) or "（なし）",
            )
        try:
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=[prompt, part],
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except TypeError:
            # older google-genai versions may not accept frequency_penalty
            config_kwargs.pop("frequency_penalty", None)
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=[prompt, part],
                config=types.GenerateContentConfig(**config_kwargs),
            )
        data = _extract_json(response.text or "{}")
        utterances: list[Utterance] = []
        speaker_mapping: dict[str, str] = {}
        used_speaker_ids: set[str] = set()
        collapsed_any = False
        for i, item in enumerate(data.get("utterances", [])):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            text, collapsed = collapse_degenerate_repetition(text)
            collapsed_any = collapsed_any or collapsed
            rel_start = float(item.get("start") or 0)
            rel_end = float(item.get("end") or rel_start + 1)
            speaker_id = normalize_speaker_id(
                str(item.get("speaker") or ""),
                speaker_mapping,
                self.settings.max_speakers,
                used_speaker_ids,
            )
            utterances.append(
                Utterance(
                    id=f"utt-{chunk_index:04d}-{i:03d}",
                    start=chunk_start + max(0, rel_start),
                    end=chunk_start + max(rel_start, rel_end),
                    speaker_id=speaker_id,
                    text=text,
                    chunk_index=chunk_index,
                )
            )
        transcript = "\n".join(utt.text for utt in utterances)
        notes = [str(note) for note in data.get("notes", [])]
        if collapsed_any:
            notes.append("degenerate repetition collapsed")
        return utterances, transcript, notes

    def update_summary(self, transcript: str, previous_summary: str = "") -> str:
        if not transcript.strip():
            return previous_summary
        if self.settings.allow_mock_gemini:
            return (previous_summary + "\n" if previous_summary else "") + "ここまでの会話の要約が更新されます。"
        try:
            from google.genai import types

            client = self._get_client()
            prompt = f"{RUNNING_SUMMARY_PROMPT}\n\n既存要約:\n{previous_summary}\n\n確定文字起こし:\n{transcript[-20000:]}"
            response = client.models.generate_content(
                model=self.settings.gemini_review_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            return (response.text or "").strip() or previous_summary
        except Exception as exc:
            return previous_summary or f"要約未生成: {exc}"

    def final_review(self, utterances: list[Utterance]) -> tuple[list[Utterance], dict[str, str], str, str]:
        if not utterances:
            return utterances, {}, "", ""
        transcript = "\n".join(
            f"[{utt.id}] {utt.speaker_id} {utt.start:.1f}-{utt.end:.1f}: {utt.text}" for utt in utterances
        )
        if self.settings.allow_mock_gemini:
            return utterances, {}, "録音全体の最終要約がここに入ります。", "ALLOW_MOCK_GEMINI=true"
        try:
            from google.genai import types

            client = self._get_client()
            response = client.models.generate_content(
                model=self.settings.gemini_review_model,
                contents=f"{FINAL_REVIEW_PROMPT}\n\n{transcript[-90000:]}",
                config=types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json"),
            )
            data = _extract_json(response.text or "{}")
        except Exception as exc:
            return utterances, {}, "", f"final review failed: {exc}"

        by_id = {utt.id: utt for utt in utterances}
        speaker_mapping: dict[str, str] = {}
        used_speaker_ids = {utt.speaker_id for utt in utterances if utt.speaker_id}
        reviewed: list[Utterance] = []
        for item in data.get("utterances", []):
            utt_id = str(item.get("id", ""))
            if utt_id in by_id:
                by_id[utt_id].text = str(item.get("text") or by_id[utt_id].text).strip()
                if item.get("speaker"):
                    by_id[utt_id].speaker_id = normalize_speaker_id(
                        str(item.get("speaker")),
                        speaker_mapping,
                        self.settings.max_speakers,
                        used_speaker_ids,
                    )
                by_id[utt_id].source = "review"
        reviewed = list(by_id.values())
        speaker_names = {str(k): str(v) for k, v in dict(data.get("speaker_names", {})).items()}
        return reviewed, speaker_names, str(data.get("summary", "")).strip(), str(data.get("notes", "")).strip()
