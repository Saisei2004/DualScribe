<div align="center">

# 🎙️ DualScribe Studio

**証拠音声付き二層ASR — 日本語長時間対話のための、高信頼な話者付き文字起こしワークベンチ**

*Evidence-grounded two-layer ASR for high-trust, speaker-attributed transcription of long Japanese conversations*

<br/>

`Gemini 2.5 Pro` × `Google Cloud Speech-to-Text` × `pyannote.audio` を、日本語形態素アラインメントで融合。<br/>
**「誰が・いつ・どの音声で・何を話したか」** を、発話単位で音声に戻って検証できる。

<br/>

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_2.5_Pro-4285F4?logo=googlegemini&logoColor=white)
![Vanilla JS](https://img.shields.io/badge/Frontend-Vanilla_JS-F7DF1E?logo=javascript&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 🧭 これは何か

会議・対談・ゼミ・インタビューのような **日本語の長時間対話** を、ローカルWebアプリ上で録音／アップロードし、次を同時に実現する研究用ワークベンチです。

- 📝 **読みやすさ**: 最終本文は Gemini 2.5 Pro が文脈を読んで生成する自然な日本語
- ⏱️ **時刻の正確さ**: Cloud STT の単語タイムスタンプを形態素アラインメントで移植
- 🗣️ **話者の一貫性**: pyannote による話者分離を「その時点の全体音声」で毎回実行し、会議全体でラベルを安定化
- 🔊 **検証可能性**: 各発話カードから、その瞬間の音声だけを再生して聞き返せる

> **設計思想**: 単一モデルでは「読みやすさ・時刻精度・話者精度・検証可能性」を同時に満たせない。
> そこで **高品質なSpeech-LLM本文を主役に据え、別STTの時刻情報とpyannoteの話者区間を後付けで融合する**「二層ASR」方式をとる。
> リアルタイムSTTは *UX演出のための非権威な表示* に限定し、確定本文は5分ごとのGemini結果に置き換える。

---

## ✨ 特徴

### 🎛️ フロントエンド — "DualScribe Studio"

スクロール一覧に頼らない、プロダクト級のUI。Apple の Liquid Glass を参照したガラス質感 + カーソル反応 + キーボード駆動。

| | |
|---|---|
| **チャットビュー** | 話者ごとに色分けされた発話カードを時系列で表示（デフォルト） |
| **フォーカスビュー** | 1発話ずつ大きく表示。`J`/`K`・矢印・クリックで移動。長い会議も読み疲れしない |
| **セッションプレーヤー** | 話者レーン付きタイムライン。**クリックでその時刻へジャンプ**、▶で全体を再生 |
| **カラオケ追従** | 再生位置に合わせて発話が自動ハイライト。手動で動かすと追従解除→ピルで復帰 |
| **⌘K コマンドパレット** | 全操作 + **発話の全文検索→ジャンプ** を一箇所に統合 |
| **証拠音声** | 各発話の再生ボタンで、その区間の音声だけを切り出して再生 |
| **話者名編集** | `SPEAKER_A/B/C` を後から実名に。全カード・要約・凡例へ即反映 |
| **信頼度表示** | STTと一致しない低信頼発話を明示（`低信頼 42%`）。修正が必要な箇所が一目で分かる |
| **カーソル反応** | 画面スポットライト・ガラスパネルの縁グロー・磁力ボタン・録音中のborder beam。`prefers-reduced-motion` 完全対応 |

**キーボードショートカット**: `R` 録音 / `S` 停止 / `Space` 再生 / `J`/`K` 発話移動 / `V` ビュー切替 / `N` 新規 / `E` 保存 / `⌘K` パレット / `/` 検索

### 🧠 STTパイプライン

| 技術 | 内容 |
|---|---|
| **二層ASR** | Gemini 2.5 Pro（本文）+ Cloud STT v1/v2（時刻・ライブ表示）+ pyannote（話者区間） |
| **かな空間アラインメント** | Gemini本文とSTT語をJanome読みでカタカナ正規化し、`SequenceMatcher` で単調アラインメント。「引っ越し/引越し」等の**表記揺れに頑健**。発話ごとに **align_confidence（時刻一致率）** を算出 |
| **全体話者分離** | チャンク確定ごとに録音全体を pyannote で再分離。再実行間で `SPEAKER_A/B` が入れ替わらないよう **ラベル安定化**（旧割当との一致数で貪欲マッチング） |
| **コンテキストプライミング** | 前チャンク末尾の発話と既知話者IDをGeminiに注入し、境界の文接続と話者一貫性を改善 |
| **反復ループ対策** | `frequency_penalty` + 決定論的な `collapse_degenerate_repetition()`（「うん。」×300→×3、数値は保護）+ プロンプト指示の三重防御 |
| **オーバーラップ結合** | 5分チャンクの15秒重複を、かな類似度 + 時間重なりで de-dup。短い相槌の誤マージを防止 |
| **薄い前処理** | highpass 70Hz + 弱いFFT denoise + loudnorm。**タイムスタンプ精度を壊す強い処理は入れない** |

---

## 🏗️ アーキテクチャ

```mermaid
flowchart TD
    subgraph Client["ブラウザ (static/)"]
        UI["DualScribe Studio<br/>チャット / フォーカス / タイムライン / コマンドパレット"]
        MIC["マイク → 16kHz PCM"]
    end

    subgraph Server["FastAPI (app/)"]
        WS["WebSocket /ws/live<br/>録音受信 + ライブSTT中継"]
        PROC["SessionProcessor<br/>チャンク処理オーケストレータ"]
    end

    subgraph Cloud["外部モデル"]
        GEM["Gemini 2.5 Pro<br/>高品質な本文"]
        STT["Cloud STT<br/>単語タイムスタンプ"]
        PYA["pyannote.audio<br/>話者区間"]
    end

    UI <-->|"REST /api/sessions"| PROC
    MIC -->|"PCM"| WS
    WS -->|"partial/final"| UI
    WS --> PROC

    PROC -->|"5分/15s overlap チャンク"| GEM
    PROC --> STT
    PROC -->|"全体音声を毎回"| PYA

    GEM --> ALIGN["かな形態素アラインメント<br/>+ align_confidence"]
    STT --> ALIGN
    PYA --> ASSIGN["話者割当 + ラベル安定化"]
    ALIGN --> MERGE["オーバーラップ結合"]
    ASSIGN --> MERGE
    MERGE --> CARDS["発話カード<br/>話者 / 時刻 / 本文 / 証拠音声"]
    CARDS --> UI
```

### 処理フロー（1チャンクあたり）

```mermaid
sequenceDiagram
    participant P as Processor
    participant G as Gemini 2.5 Pro
    participant S as Cloud STT
    participant Y as pyannote

    Note over P: 5分チャンク切り出し（前チャンク末尾を文脈注入）
    par 並列
        P->>G: 音声 + 文脈プロンプト
        G-->>P: 発話JSON（本文・話者・粗い時刻）
    and
        P->>S: 音声
        S-->>P: 単語 + タイムスタンプ
    end
    P->>P: かな空間アラインメント → 時刻移植 + confidence
    P->>Y: 録音全体を再分離
    Y-->>P: 話者区間
    P->>P: 話者割当 + ラベル安定化 + オーバーラップ結合
    Note over P: 発話カード確定 → UIへ
```

---

## 🚀 セットアップ

### 前提

- **Python 3.13**
- **ffmpeg**（音声正規化・PCM→WAV変換・発話クリップ切り出しに必須）
- **Google Cloud プロジェクト**（Vertex AI / Gemini + Cloud Speech-to-Text 有効化）
- **Hugging Face トークン**（pyannote を使う場合。`pyannote/speaker-diarization-community-1` の利用許可が必要）

### インストール

```bash
git clone https://github.com/Saisei2004/DualScribe.git
cd DualScribe

python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

> `torch` / `pyannote.audio` を含むため初回インストールは重めです。話者分離が不要なら `.env` で `ENABLE_PYANNOTE=false` にし、これらを省いても本文・時刻機能は動きます。

### 認証

```bash
# GCP（Vertex AI / Gemini + Cloud STT）
gcloud auth application-default login
gcloud auth application-default set-quota-project <YOUR_PROJECT_ID>

# Hugging Face トークン（macOS Keychain 推奨。.env に直書きも可）
security add-generic-password -a "$USER" -s huggingface -w <HF_TOKEN> -U
```

### 設定

`.env.example` をコピーして `.env` を作成:

```bash
cp .env.example .env
```

| 変数 | 既定 | 説明 |
|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | — | GCPプロジェクトID |
| `GOOGLE_CLOUD_LOCATION` | `global` | Vertexロケーション |
| `GEMINI_MODEL` | `gemini-2.5-pro` | 本文生成モデル |
| `GEMINI_REVIEW_MODEL` | `gemini-2.5-flash` | 途中要約・最終校正モデル |
| `GEMINI_THINKING_BUDGET` | `512` | thinking budget |
| `GEMINI_FREQUENCY_PENALTY` | `0.3` | 反復ループ抑制（0で無効） |
| `ENABLE_CLOUD_STT` | `true` | ライブ表示 + word timestamp |
| `STT_MODEL` | `latest_long` | Cloud STTモデル |
| `ENABLE_PYANNOTE` | `true` | 話者分離。false時はGemini推定にフォールバック |
| `ENABLE_AUDIO_PREPROCESSING` | `true` | 薄い前処理（highpass/denoise/loudnorm） |
| `ALLOW_MOCK_GEMINI` | `false` | trueでGemini呼び出しをモック（UI検証用） |

（全項目は `.env.example` / `app/config.py` を参照）

### 起動

```bash
. .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8789
```

ブラウザで **http://127.0.0.1:8789** を開く。

---

## 📖 使い方

1. **ファイル文字起こし** — 音声/動画をドラッグ&ドロップ、または「ファイル」ボタン。5分チャンクごとに順次確定
2. **ライブ録音** — 「録音」ボタン。録音中はライブSTTが流れ、5分ごとにGemini確定発話が積み上がる。停止で全体を最終処理
3. **追記録音** — 既存のライブセッションに続きを録音（接続断でも録音済みデータは保持）
4. **確認** — タイムラインをクリックしてシーク、▶で全体再生（発話が自動追従）、発話の再生ボタンでその区間だけ聞き返し
5. **編集** — 話者名を実名に変更、⌘Kで発話を全文検索してジャンプ、「保存」でJSON書き出し

---

## 🔌 API

| Method | Path | 用途 |
|---|---|---|
| `POST` | `/api/sessions/upload` | ファイルアップロード処理開始 |
| `POST` | `/api/sessions/live` | 新規ライブセッション作成 |
| `GET`  | `/api/sessions` | セッション一覧 |
| `GET`  | `/api/sessions/{id}` | セッション取得 |
| `POST` | `/api/sessions/{id}/speakers/{speaker_id}` | 話者名更新 |
| `POST` | `/api/sessions/{id}/chunks/{index}/retry` | エラーチャンク再処理 |
| `POST` | `/api/sessions/{id}/export` | JSON書き出し |
| `GET`  | `/api/sessions/{id}/audio` | セッション全体音声（全体再生用） |
| `GET`  | `/api/sessions/{id}/utterances/{uid}/audio` | 発話音声クリップ取得 |
| `WS`   | `/ws/live/{id}` | 録音PCM送信 + ライブSTT受信 |

---

## 🗂️ プロジェクト構成

```
DualScribe/
├── app/
│   ├── main.py            # FastAPIルート・WebSocket録音・セッションAPI
│   ├── processor.py       # チャンク処理オーケストレータ・全体話者分離
│   ├── gemini_service.py  # Gemini本文生成・途中要約・最終校正
│   ├── stt_service.py     # Cloud STT ライブ表示 + word timestamp
│   ├── diarization.py     # pyannote読み込み・話者ID正規化
│   ├── text_alignment.py  # かな形態素アラインメント・confidence・反復collapse
│   ├── merge.py           # オーバーラップ結合
│   ├── audio.py           # ffmpeg前処理・PCM/WAV変換・クリップ切り出し
│   ├── models.py          # SessionState / Utterance / SpeakerProfile
│   ├── store.py           # session.json 永続化
│   └── config.py          # .env 読み込み
├── static/
│   ├── index.html         # DualScribe Studio シェル
│   ├── app.js             # UI状態・録音・タイムライン・パレット・カラオケ
│   └── styles.css         # Liquid Glass テーマ
├── docs/ARCHITECTURE.md   # 設計の深掘り
├── requirements.txt
└── .env.example
```

---

## 🔬 研究的背景

本システムの新規性は、**高品質なSpeech-LLM本文に、別STTの時刻情報とpyannoteの話者区間を日本語形態素アラインメントで融合し、発話単位の証拠音声へ戻れる長時間対話記録を作る**点にある。

**比較対象**: Gemini単独 / Cloud STT単独 / WhisperX系 / pyannote+Whisper系
**評価指標**: CER・形態素WER・表記揺れ許容CER（本文） / 発話時刻MAE（時刻） / DER・JER・話者ID入れ替わり回数（話者） / 発話カード3点一致率（統合） / 要約の根拠発話ID付与率

**主な参考文献**:
- [WhisperX: Time-Accurate Speech Transcription of Long-Form Audio](https://arxiv.org/abs/2303.00747)
- [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
- [MOVER: Combining Multiple Meeting Recognition Systems](https://arxiv.org/html/2508.05055)
- [Lenient Evaluation of Japanese Speech Recognition](https://arxiv.org/abs/2306.04530)
- [Gemini Audio understanding](https://ai.google.dev/gemini-api/docs/audio) / [Cloud STT model adaptation](https://docs.cloud.google.com/speech-to-text/docs/adaptation-model)

詳細は [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) を参照。

---

## 🛣️ ロードマップ

- [ ] VADでチャンク境界を無音にスナップ（境界の重複・欠落・幻覚を発生源から削減）
- [ ] 「STTに対応語なし ∧ 無音」区間の幻覚自動削除
- [ ] 整列失敗セグメントの forced-aligner フォールバック（タイムスタンプ被覆率100%へ）
- [ ] STT phrase hints のドメイン別切替UI
- [ ] 話者埋め込みキャッシュで長尺の全体話者分離を高速化
- [ ] CER / WER / DER / timestamp MAE の自動評価ハーネス

---

## ⚠️ 注意

- 本アプリは **実際の Gemini / Cloud STT / pyannote を呼び出します**。録音・アップロードで **GCP課金が発生**します。
- ライブSTTは非権威（UX表示用）。確定本文は Gemini 結果です。
- 録音データ（`work/`）と `.env` は **リポジトリに含まれません**（`.gitignore` 済み）。医療面談など機微な音声を扱う場合は取り扱いに十分注意してください。
- 研究用プロトタイプです。本番運用にはセキュリティ・スケーラビリティの追加設計が必要です。

---

## 📄 ライセンス

[MIT](LICENSE)

<div align="center"><sub>Built with Gemini 2.5 Pro · Google Cloud STT · pyannote.audio · FastAPI · Vanilla JS</sub></div>
