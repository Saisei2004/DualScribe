# Architecture — DualScribe Studio

二層ASRパイプラインとフロントエンドの設計を、実装レベルで解説する。

## 1. 全体思想

**「読みやすさ・時刻精度・話者精度・検証可能性」を単一モデルで同時に満たすのは難しい**という前提に立ち、それぞれが得意なモジュールを融合する。

| 役割 | 担当 | 権威性 |
|---|---|---|
| 確定本文 | Gemini 2.5 Pro | ✅ 権威（最終本文） |
| ライブ表示 | Cloud STT v2 streaming | ❌ 非権威（UX演出） |
| 単語タイムスタンプ | Cloud STT v1 streaming | ✅ 時刻の主候補 |
| 話者区間 | pyannote.audio | ✅ 話者の主候補 |

Gemini の推定タイムスタンプは長尺でドリフトするため信用せず、STT の word timestamp を形態素アラインメントで移植する。

## 2. データモデル（`app/models.py`）

```
SessionState
├── id, mode(file|live), status(created|recording|processing|done|error)
├── duration, source_path, normalized_wav_path
├── chunks[]        ChunkState(index, start, end, status, error, ...)
├── stt_words[]     WordStamp(text, start, end, confidence)
├── speakers{}      SpeakerProfile(id, label, name, suggested_name, editable)
├── utterances[]    Utterance(id, start, end, speaker_id, text, source,
│                             final, chunk_index, audio_url, align_confidence)
├── live_transcript, running_summary, final_summary, final_review_notes
├── logs[]
└── recording_revision   # 追記録音と古い処理の競合を防ぐ番号
```

セッションは `work/sessions/<id>/session.json` に永続化される（`store.py`、tmp+rename でアトミック保存）。

## 3. チャンク処理（`app/processor.py`）

### チャンク分割

- チャンク長 300秒 / オーバーラップ 15秒（step = 285秒） / 同時処理数 2
- ファイル: `normalize_to_wav16` で16kHz mono WAV化 → `make_chunks`
- ライブ: `live.pcm` に追記保存し、300秒到達ごとに `process_live_chunk_from_pcm`

### 1チャンクの流れ

1. **コンテキスト取得** — 前チャンク末尾の発話（最大6件）と既知話者IDを収集（`_chunk_context`）
2. **並列実行**
   - `gemini.transcribe_chunk(audio, chunk_start, index, context_tail, speaker_hints)` → 発話JSON
   - `stt.transcribe_wav_streaming(audio, chunk_start)` → word timestamps
3. **アラインメント** — `align_utterances_to_stt`（かな空間、`to_thread` で実行）
4. **オーバーラップ結合** — `merge_chunk_utterances`
5. **全体話者分離をスケジュール** — `_schedule_global_diarization`（非同期）
6. **途中要約** — `gemini.update_summary`（`to_thread`）

> 重いネットワーク/CPU処理はすべて `asyncio.to_thread` に逃がし、`/ws/live` の受信ループを塞がない。

## 4. かな空間アラインメント（`app/text_alignment.py`）

**課題**: Gemini は漢字で「引っ越し」、STT はかなで「ひっこし」と出すため、表層形の照合では一致しない。

**解法**: 両者を Janome の読み（`token.reading`）でカタカナ正規化し、句読点・記号を除去してから照合する。

```
Gemini本文 ──(to_kana)──▶ カタカナ列 A
STT word列 ──(to_kana)──▶ カタカナ列 B（各文字に時間スパンを保持）
                              │
              SequenceMatcher(A, B, autojunk=False)
                              │
              matching blocks（単調・両軸昇順）
                              │
     各発話 = A上の範囲 → 重なるblock → B上の時間へ写像
                              │
     align_confidence = 一致文字数 / 発話文字数
```

- confidence ≥ `min_confidence`(0.35) の発話のみ STT 時刻を採用。それ未満は Gemini 推定時刻を保持（暴れないように）
- タイムラインの単調性を緩く保つため、低信頼発話は直前の end 以降へシフト
- STT が空なら全発話 confidence=0、時刻は据え置き

**反復ループ対策**: `collapse_degenerate_repetition("うん。"×300)` → `"うん。"×3`。正規表現 `(.{1,6}?)\1{3,}` で短い繰り返し単位を検出し、数字の羅列（SpO2値など正当な繰り返し）は保護する。決定論的なので最終防衛線として常時有効。

## 5. 全体話者分離（`app/processor.py`）

チャンク局所ではなく**その時点の録音全体**で pyannote を実行する。理由: チャンクごとに話者IDがリセットされると同一人物が別ラベルになり、会議全体の一貫性が崩れるため。

```
_apply_global_diarization(session_id):
    lock（セッション毎に直列化）
    if 音声長の増分 < 1.0s: skip   # 連続チャンク完了のコアレス
    wav = 全体音声スナップショット（normalized wav / live.pcm→wav）
    diar = pyannote(wav)
    previous = {utt.id: 現在のspeaker_id}
    assigned = assign_speakers(utterances, diar)  # 区間の最大重なりで割当
    _stabilize_speaker_labels(previous, assigned) # ★ラベル安定化
    utterances = assigned
```

### ラベル安定化（`_stabilize_speaker_labels`）

pyannote のクラスタ順は再実行のたびに変わりうる（=first-appearance順が入れ替わり `SPEAKER_A/B` が視覚的に反転する）。これを防ぐため、**新ラベルと旧ラベルを「同一発話での一致数」で貪欲マッチング**して旧IDへ引き戻す。

- 一致数の多いペアから順に new→old を確定
- 対応の付かない新ラベルは未使用のIDへ割当（衝突時は空きIDを探索）
- ユニットテスト: A↔B反転の復元 / 新話者の保持 / ラベル衝突の解消

## 6. オーバーラップ結合（`app/merge.py`）

15秒重複区間で、前チャンク末尾と次チャンク先頭の重複発話を除去する。

- 直近20発話とのみ比較（時間重なり or ギャップ3秒以内）
- 類似度は **かな類似度**（`kana_similarity`）で判定
- **短い相槌の誤マージを防止**: ≤4文字は類似0.85 + 時間重なり50%以上を要求、≤10文字は0.7、それ以上は0.55
- 重複時はチャンク境界から遠い（中心側の）発話を残す

## 7. Gemini処理（`app/gemini_service.py`）

- `transcribe_chunk`: `gemini-2.5-pro`, temperature 0.1, `response_mime_type=application/json`, `thinking_budget=512`, `frequency_penalty=0.3`
  - プロンプトに逐語指示・反復禁止・補完禁止を明記
  - `CONTEXT_PROMPT` で前チャンク末尾と話者IDを注入
- `update_summary`: `gemini-2.5-flash` で途中要約を更新
- `final_review`: 録音全体を見て軽い校正・話者名候補・最終要約。**意味を変える補完は禁止**

## 8. Cloud STT（`app/stt_service.py`）

- ライブ表示: v2 `StreamingRecognize`（interim results, auto punctuation, 240秒でstream rotation）。queueが詰まったら録音を止めずdrop（非権威）
- word timestamp: v1 streaming（`enable_word_time_offsets=True`）
- phrase hints: `DEFAULT_MEDICAL_HINTS`（用途に応じて差し替え可能）

## 9. 音声前処理（`app/audio.py`）

- 方針: **タイムスタンプの基準になるため強い処理を入れない**
- highpass 70Hz + `afftdn=nr=3:nf=-25`（弱いFFT denoise）+ `loudnorm=I=-23:TP=-2:LRA=7`
- VADトリムは正規化WAVの先頭のみ保守的に。ライブPCM→WAVは**トリムなし**（PCM時間軸を正典とするため）
- 全ffmpeg出力は tmp+rename でアトミック化（書き込み途中のWAVを配信しない）

## 10. フロントエンド（`static/`）

### ビュー

- **チャットビュー**（既定）: 発話カードの時系列。ノードは data-id で再利用（毎ポーリング再生成しない）
- **フォーカスビュー**: 現在の1発話を中央に。前後はゴースト表示

### タイムライン（canvas）

- 話者ごとに色分けしたレーン。低信頼発話は薄く描画。チャンク境界に縦線
- signature キャッシュで不要な再描画を回避（発話時刻・話者・focus・chunk状態の集約値で判定）
- クリックでシーク + 該当発話へフォーカス。ホバーで時刻ツールチップ

### 全体再生 + カラオケ追従

- `GET /api/sessions/{id}/audio` を `<audio>` にロード
- rAF ループで playhead を更新し、再生位置の発話へ自動フォーカス（`followPlayhead`）
- ユーザーが手動で発話移動 or シークすると追従解除 → 「▶ 再生位置に追従」ピルで復帰

### コマンドパレット（⌘K / `/`）

- `<dialog>` ベース（focus trap・Escape・backdrop無料）
- コマンド（subsequenceファジー一致）+ 発話の全文検索を統合。Enter でジャンプ

### 状態機械の要点

- `state.starting` フラグで getUserMedia 待ち中の他操作をガード
- `recordingAttempt` / `pollGeneration` 世代カウンタで stale な非同期結果を破棄
- WebSocket切断でも録音済みPCMを保持し、追記録音で再開可能
- Speakers パネルは `session.speakers` が空でも `utterances[].speaker_id` からフォールバック

## 11. 既知の制約

- 全体話者分離は録音が伸びるほど重い。2時間級ではチャンク間隔内に終わらない可能性 → 間引き or 話者埋め込みキャッシュが必要
- アラインメントは実用的近似。動的計画法での厳密な時刻単調性、音素/かな化照合の併用で強化余地
- 多人数・重なり発話では話者ID入れ替わりが起きうる
