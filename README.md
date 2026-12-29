# Perla

[![CI](https://github.com/rewatiramanprasad/perla-live/actions/workflows/ci.yml/badge.svg)](https://github.com/rewatiramanprasad/perla-live/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Platform: macOS & Windows](https://img.shields.io/badge/Platform-macOS%20%26%20Windows-informational.svg)](#quick-start)
[![Perla Voice v4](https://img.shields.io/badge/Perla%20Voice%20v4-Cute%20Swara%20Hinglish-FFD21E.svg)](https://huggingface.co/ramanprasad/perla-qwen3-tts-0.6b-hinglish)
[![Perla Voice v4 Dataset](https://img.shields.io/badge/Dataset-Cute%20Swara%20v4%20(3.9k%20clips)-FFD21E.svg)](https://huggingface.co/datasets/ramanprasad/perla-hinglish-cute-swara-tts-v4)
[![Perla Ears v1](https://img.shields.io/badge/Perla%20Ears%20v1-Whisper%20Hinglish-FFD21E.svg)](https://huggingface.co/ramanprasad/perla-whisper-large-v3-turbo-hinglish)

A lightweight, hands-free, Gemini-Live style personal voice assistant for **macOS (Apple Silicon)** and **Windows 10/11** — built for natural **English & Hinglish** voice interaction, ultra-low idle CPU (~0.3%–1%), and 100% local-first privacy.

Run Perla with its built-in **Standalone Streaming Brain** (free tiers on Groq, Google Gemini AI Studio, NVIDIA NIM, or 100% offline Ollama), wrap a live interactive terminal TUI (**Antigravity CLI `agy`**, **Claude Code `claude`**, or any custom CLI), or use **Zero-LLM Local-Only Mode** with zero subscriptions and zero API keys.

---

## Table of Contents

- [Features](#features)
- [Highlights](#highlights)
- [Quick Start](#quick-start)
- [Using Perla Without Any Paid Subscription (macOS & Windows)](#using-perla-without-any-paid-subscription-macos--windows)
- [Custom Open-Source Hinglish Voice & Ears Models (Apple Silicon MLX)](#custom-open-source-hinglish-voice--ears-models-apple-silicon-mlx)
- [CLI Modes & Flags](#cli-modes--flags)
- [Feature Guide](#feature-guide)
- [Voice Commands & Hotkeys Cheat Sheet](#voice-commands--hotkeys-cheat-sheet)
- [Privacy, Security & Async Diagnostic Logs](#privacy-security--async-diagnostic-logs)
- [Architecture & Project Structure](#architecture--project-structure)
- [Configuration (`config.yaml` & `~/.perla/secrets.env`)](#configuration-configyaml--perlasecretsenv)
- [Testing & Verification](#testing--verification)
- [License](#license)

---

## Features

| Category | What You Get Out of the Box |
|---|---|
| **Hands-Free Voice & Wake Engine (Waves 1–3)** | Hardware AEC (`VoiceProcessingIO`), ~2 ms adaptive barge-in, **Global Hold-to-Talk (`Hold ⌥Space`)**, independent **Speaker Mute**, Silero VAD, zero-training `sherpa-onnx` KWS + hybrid speech wake fallback (Indian-English/Hinglish tuned), macOS 26 `SpeechAnalyzer` + hardened local MLX / Faster-Whisper STT (`stdio_guard.py` PTY-safe), Acoustic Smart Turn, dynamic Hinglish prosody (question/empathy/upbeat) + 40 Roman-Hindi pronunciation fixes + 28 Hinglish homograph disambiguators + speech entity normalizer, gapless audio DSP, zero-disk Edge Neural TTS, offline **Chatterbox Multilingual MLX** (10s voice clone + idle auto-unload), true chunk-streaming **Qwen3-TTS** (Perla Voice v4: 8-bit `TTFA ~245ms`, 4-bit `TTFA ~221ms`, anti-loop `max_tokens` cap & idle-window prefetch), **Kokoro Multi-Lang Hindi** (`hf_alpha`/`hf_beta`), optional **Sarvam AI Bulbul**, and mute-releases-mic privacy (`0%` CPU, orange mic dot OFF). |
| **Custom Hinglish Voice & Ears (Open-Source MLX)** | 100% offline Apple Silicon MLX custom fine-tuned models & dataset on Hugging Face: **[Perla Voice v4 (Cute Swara Edition)](https://huggingface.co/ramanprasad/perla-qwen3-tts-0.6b-hinglish)** + open dataset [`ramanprasad/perla-hinglish-cute-swara-tts-v4`](https://huggingface.co/datasets/ramanprasad/perla-hinglish-cute-swara-tts-v4) (3,848 train + 95 val 24kHz Parquet clips; 8-bit `TTFA ~245ms` / `RTF ~0.49x` & 4-bit `TTFA ~221ms` / `RTF ~0.43x`; Dual-Script Roman-Hinglish pre-processor, 28 Hinglish homograph disambiguators, entity normalizer, proportional anti-loop `max_tokens` cap & MLX-safe post-synthesis idle-window prefetch) and **[Perla Ears v1](https://huggingface.co/ramanprasad/perla-whisper-large-v3-turbo-hinglish)** (`whisper-large-v3-turbo` LoRA, ~442 MB, `MUCS-Hinglish` WER **86.40% -> 42.15%**, clean pure Roman Hinglish output + hardened `~/` tilde paths, `secrets.env` overrides & `stdio_guard.py`). |
| **Universal Interactive Visual Tutor (V2 & V3)** | Works on **any website or macOS app** (Chrome, VS Code, Colab, Screener, WhatsApp, AWS, Excel, etc.). Dual-window macOS overlay (`ui/PerlaPointer.swift`): click-through full-screen visual canvas + non-activating frosted glass pill (`💡 Explain` / `Aur Deep` 2–3 layer progressive disclosure, `Next →`, `← Back`, `⏸/▶ Pause`, `🎙 Ask`, `✕ Stop`, 1-tap Micro-Quiz chips, hover-paused countdown, shortcuts `⌥→`, `⌥←`, `⌥E`, `⌥P`, `⌥Esc`). Includes **On-Screen Live Annotations V3** (animated glowing Bézier `connector` arrows, numbered `badge_pin`, `🟢 GREEN FLAG / 🚩 RED FLAG` stamps, frosted blur `occlusion` veils), **Hardware PortAudio Beat Sync** (`samples_emitted`), **Amber Doubt Mode**, **16-bar Voice Feynman Explain-Back**, **Mentor FSRS-6/Elo/CFI Checkpoints**, and **3-Tier Self-Healing Scroll & Tab Drift Anchors** (Chrome DOM/scroll + `AXUIElement` + Apple Vision OCR). |
| **5-Layer Zero-Token Screen Watcher** | Local-first continuous screen awareness (`perla/vision/screen_watcher.py`): Layer 0 Privacy Gate (auto-pauses on messaging/banking/passwords), Layer 1 `160×90` thumbnail diff (`<3%` skip), Layer 2 Apple Silicon Vision OCR (`VNRecognizeTextRequest`) rolling text-delta timeline (`0o600`), Layer 3 local error/dwell triggers, and Layer 4 text-first / `640px` ROI-crop context (**95–99% token savings**). |
| **Perla Voice-First Orchestrator (Phase 1 & 2)** | Non-blocking `WorkerPool` (max 4 concurrent workers, per-repo write-lock serialization, process-tree cancellation), smart `OrchestratorRouter` (direct fast chat vs background worker delegation via `"background mein karo"` or multi-step coding/research tasks), voice & Telegram commands (`"workers status"`, `"running tasks"`, `"cancel task 1"`, `"sab tasks cancel karo"`, `"task 1 ka result batao"`, `/workers` — personal todos `"my tasks"` untouched), Brain tools (`delegate_task`, `list_worker_tasks`, `cancel_worker_task`), and Dashboard **Live Workers** panel (`/api/workers*`, SSE `workers_active`, CSRF-locked Cancel/Cancel-All). |
| **Live PTY & Standalone AI Brains** | Wrap live interactive **`agy`** or **`claude`** TUI (with scoped Claude Code session watching), run the built-in **Standalone Streaming Brain** (`auto` failover across Groq, Gemini, NVIDIA NIM, Apple `FoundationModels`, and local Ollama), or use **Zero-LLM Local-Only Mode** — plain `perla-live` auto-enables both Dashboard and Telegram Bridge when credentials exist. |
| **Perla Flow Dictation** | Global push-to-dictate (**`⌥D`** on macOS / **`Alt+Shift+D`** on Windows) into any focused app with app-aware formatting (Slack, Email, IDE, Terminal), personal dictionary, fail-closed password/secure-field refusal, atomic clipboard preservation, and `"undo dictation"`. |
| **Perla Anywhere 2.0 (Telegram)** | Private zero-port Telegram phone bridge routing live turns into **both `agy` and `claude` PTYs** (zero laptop TTS leak), **Category-Pinned Sessions** (`/study`, `/cat`, `/sessions` with native `agy --resume <id>`), interactive inline buttons (`Approve`/`Deny` HITL, `/mission`, `/capture`), phone photo vision/OCR, document Q&A, fail-closed laptop-to-phone file delivery, and multi-session watcher/router. |
| **Senior SWE Mentor Engine** | Pure-Python **FSRS-6** spaced repetition (`~/.perla/mentor.db`) over an 8-pillar, 44-concept 5-YoE Skill DAG with sticky Hinglish memory tricks, Voice Study/Drill modes, Telegram `/quiz`, `/radar` & `/roast`, clipboard **Code Review Roast** (`"code roast karo"`), Obsidian vault sync, work-friction bridge, and offline **8-Pillar Visual Weakness Radar** in the Dashboard. |
| **Terminal & Build Hook Copilot** | Opt-in `zsh` / `bash` / `PowerShell` hooks (`perla-doctor --install-shell-hook`) with source-side & read-side secret scrubbing, automatic build-failure & long-command-done alerts (Telegram `[Explain Error]` / `[Send to agy]`), low-battery, and end-of-day uncommitted-git nudges. |
| **Multi-User Voiceprint & Auto-Learn** | Local multi-person speaker lock (`~/.perla/voiceprints/<name>.npy`) via 3D-Speaker CAM++ ONNX + DSP MFCC fallback, live AEC-matched 6×5s enrollment, drift-guarded EMA auto-learn (`_anchor.npy`), legacy single-owner auto-migration, and `"main kaun hoon"` / `"who am i"` speaker recognition. |
| **Focus Guardian (Opt-In)** | Tracks focused vs distracting apps and frontmost browser tabs (YouTube, Instagram, Reddit, Netflix, X.com, etc.), delivers Hinglish nudges after configurable streaks (respecting active calls, DND, mute, and `follow_up=False`), and reports daily focus score (`"focus score"` / `"aaj ka focus"`). |
| **Local Control Center & Second Brain RAG** | Zero-dependency localhost-only Pearl UI (`http://127.0.0.1:7788`, CSRF/Origin/Host-locked, write-only `0600` secrets) with offline **Second Brain Folder RAG** (SQLite WAL + FTS5 + bilingual Hinglish↔English RRF citations across PDF, PPTX, XLSX, CSV, Markdown & code). |
| **Everyday OS, Memory, Vision, MCP & Meetings** | Hybrid Hinglish-English personal memory (`USER.md` + `MEMORY.md` + RRF), ~1 ms OS/media/window-tiling/routines, restart-safe alarms/todos, privacy-guarded multimodal vision & doc/YouTube/web reader, Google Calendar `.ics`, MCP stdio servers + 3-layer safe Playwright browser HITL, respectful proactive companion, and consent-first local meeting copilot. |

---

## Highlights

- **Cross-Platform Native Performance (macOS Apple Silicon + Windows 10/11)** — ~0.3%–1% idle CPU and ~135 MB resident RAM on Apple Silicon (`mlx-whisper` + compiled Swift helpers). On Windows 10/11, Perla automatically uses **Faster-Whisper** (CUDA `float16` or CPU `int8`), **Windows ConPTY (`pywinpty`)**, **Windows UIA** active browser URL extraction, zero-dependency Win32 global hotkeys (`Ctrl+Shift+Space` / `Ctrl+Shift+M`), and a low-CPU Tkinter Living Pearl HUD with optional `pystray` system-tray integration.
- **Living Pearl Orb HUD, Hold-to-Talk & Independent Speaker Mute** — Compiled Cocoa/Carbon/QuartzCore floating orb (`ui/perla-hud`, ~0% idle CPU) with real-time syllable ripples, auto-flipping glass reply bubble (live streaming captions, 4-bar voice waveform / thinking dots, click-to-copy, hover pause), magnetic edge snapping across restarts, Pearl/Midnight/Aurora themes, contextual emoji badges, **Global Keyboard Hold-to-Talk (`Hold ⌥Space`)** for uninterrupted long prompts (ignores silence timeouts while held; quick tap `<0.30s` hands off to auto-VAD), and a clean 4-button hover bar (**Mic Mute `⌥⇧M`**, independent **Speaker Mute** silencing TTS + chimes while keeping mic listening & live HUD captions active, **Stop `⌥⇧S`**, and **Capture Screen**).
- **Hardware AEC, Adaptive Barge-In, Zero-Training KWS, Voiceprint Lock & Smart Turn** — Uses native macOS CoreAudio `VoiceProcessingIO` (`ui/perla-aec`, automatic PortAudio fallback) + adaptive speaker echo calibration so you can interrupt Perla mid-sentence in ~2 ms on earbuds or speakers. Two-stage RMS + **Silero ONNX VAD** (~5 MB RAM), **zero-training `sherpa-onnx` custom KWS** via plain-text `~/.perla/keywords.txt` (`wake`/`sleep`/`stop`, with `openWakeWord` and Silero/Whisper fallback saving ~480 MB RAM), optional **Owner Voiceprint Lock** (3D-Speaker CAM++ ONNX + offline DSP MFCC/pitch fallback so TV/YouTube/roommates don't hijack Perla), **Acoustic Semantic Smart Turn** (`pipecat-ai/smart-turn` INT8 ONNX + zero-dep Hinglish/English prosody fallback), macOS 26 **`SpeechAnalyzer`** live captions (`ui/perla-stt`) with smart hybrid routing to MLX Whisper (`large-v3-turbo`), Bluetooth A2DP-safe `prefer_builtin_mic`, and optional `stt.idle_unload_seconds`.
- **Mute/Unmute Privacy & Auto-Healing Capture** — Muting releases the hardware microphone completely (`0%` capture CPU, macOS orange mic dot **OFF**); unmuting or pressing Push-to-Talk restarts a fresh capture stream and resets VAD/KWS state cleanly, backed by a 5-second capture stall auto-heal watchdog.
- **Custom Open-Source Hinglish Voice v4 & Ears v1 (Apple Silicon MLX)** — Run Perla 100% offline with our public Hugging Face Hinglish models: **[Perla Voice v4 (Cute Swara Edition)](https://huggingface.co/ramanprasad/perla-qwen3-tts-0.6b-hinglish)** trained on our open dataset [`ramanprasad/perla-hinglish-cute-swara-tts-v4`](https://huggingface.co/datasets/ramanprasad/perla-hinglish-cute-swara-tts-v4) (3,848 train + 95 val 24kHz Parquet clips) with local **8-bit (`TTFA ~245ms`, `RTF ~0.49x`)** and **4-bit (`TTFA ~221ms`, `RTF ~0.43x`)** MLX builds, Dual-Script Roman-Hinglish pre-processor, 28 Hinglish homograph disambiguators + speech entity normalizer, proportional anti-loop `max_tokens` cap, and MLX-safe post-synthesis idle-window prefetch — paired with **[Perla Ears v1](https://huggingface.co/ramanprasad/perla-whisper-large-v3-turbo-hinglish)** (`whisper-large-v3-turbo` tech-Hinglish LoRA, ~442 MB local, `MUCS-Hinglish` WER **86.40% -> 42.15%**) and a thread-safe stdio guard (`perla/utils/stdio_guard.py`) that keeps live PTY/TUIs spotless.
- **Universal Interactive Visual Tutor (V2 & V3) & 5-Layer Zero-Token Screen Watcher** — Guided interactive teaching across **any website or macOS app** via a dual-window native overlay (`ui/PerlaPointer.swift`, `perla/ui/guided_tour.py`, `perla/ui/anchor_tracker.py`) with progressive `💡 Explain` / `Aur Deep` pills, 1-tap micro-quizzes, Live Annotations V3 (Bézier arrows, numbered pins, green/red flags, predict-reveal blur veils), PortAudio `samples_emitted` beat sync, Amber Doubt Mode, 16-bar Voice Feynman Explain-Back, Mentor FSRS-6/Elo/CFI checkpoints, and 3-tier self-healing scroll/tab anchors — backed by a **5-layer Zero-Token Screen Watcher** (`perla/vision/screen_watcher.py`) achieving **95–99% token savings**.
- **Standalone Streaming Brain + Voice Upgrade (Waves 1–3) Multi-Engine TTS** — Pure-stdlib SSE streaming straight into an incremental `ClauseSplitter` -> dynamic context prosody (question/empathy/upbeat) & 40 Roman-Hindi pronunciation fixes -> **zero-disk streaming Edge Neural TTS** (`en-IN-NeerjaExpressiveNeural` + automatic Devanagari `hi-IN-SwaraNeural`) with gapless audio DSP (trailing-silence trim, 9ms cosine edge fades/crossfade, punctuation-aware pauses) and 12 instant 0 ms intent-bucketed normalized backchannels (also active on live `agy`/`claude` PTY turns). Also supports 100% free offline **Chatterbox Multilingual MLX** (`tts.engine: "chatterbox"` + 10s `~/.perla/voice_ref.wav` voice clone + idle auto-unload), true chunk-streaming **Qwen3-TTS MLX** (~243 ms TTFA on 4-bit MLX, opt-in Roman-to-Dual-Script Hinglish bridge & auto-reload), **Kokoro Multi-Lang Hindi** (`hf_alpha`/`hf_beta`), optional **Sarvam AI Bulbul** (`SARVAM_API_KEY` with instant silent failover to Edge-TTS), and macOS `say`.
- **Perla Voice-First Orchestrator (Phase 1 & 2)** — Non-blocking `WorkerPool` (max 4 concurrent background workers, per-repo write-lock serialization, full process-tree cancellation) paired with a smart `OrchestratorRouter` that keeps quick queries direct while delegating `"background mein karo"` or multi-step coding/research requests cleanly, managed via voice/Telegram commands (`/workers`, `"workers status"`, `"cancel task 1"`), Brain tools, and the Dashboard **Live Workers** panel.
- **True Live PTY Mode (`agy` / `claude`) + Headless Mode (`--headless`)** — Talk hands-free or type normally inside live `agy` or `claude` (with native Claude Code `~/.claude/projects/**/*.jsonl` watcher), or run headless as a menu-bar/tray assistant with opt-in login autostart.
- **Local Pearl Visual Control Center & "Second Brain" Folder RAG** — Zero-dependency localhost-only Pearl UI (`perla-dashboard` / `perla-live --dashboard` on `http://127.0.0.1:7788`, CSRF/Host/Origin-guarded, write-only `0600` secrets, dark/light themes) plus incremental **Local Second-Brain Folder RAG** (SQLite WAL + FTS5 + bilingual Hinglish↔English RRF search with exact file/section citations across PDF, PPTX, XLSX, CSV, Markdown & code, strict symlink root-containment, and secret exclusion).
- **Everyday Superpowers, 100% Private & Free-Tier Ready** — Hybrid Hinglish-English semantic memory (`USER.md` + `MEMORY.md` + RRF), ~1 ms local OS/media/tiling/routines, restart-safe alarms & todos (`~/.perla/tasks_state.json`), YouTube/webpage/local document Q&A, privacy-guarded multimodal vision, zero-OAuth Google Calendar `.ics` sync + MCP tool servers, respectful proactive companion, consent-first local meeting copilot, zero-port single-user Telegram phone bridge, voice self-diagnostics, and async write-only auto-cleaning logs.

---

## Quick Start

### Requirements

- **macOS on Apple Silicon** (M1/M2/M3/M4+) **or Windows 10 / 11**
- **Python 3.10–3.13** (recommended: Python 3.12 via [`uv`](https://docs.astral.sh/uv/))
- **`ffmpeg`** (`brew install ffmpeg` on macOS, `winget install Gyan.FFmpeg` on Windows) — used for Edge Neural TTS & Telegram voice notes
- **Microphone permission** granted to your terminal / IDE (*macOS: System Settings -> Privacy & Security -> Microphone*; *Windows: Settings -> Privacy & security -> Microphone*)
- **LLM backend (pick any — or run Zero-LLM Local-Only)**:
  - Free API key(s) in `~/.perla/secrets.env` (Groq, Google Gemini AI Studio, NVIDIA NIM) or local **Ollama**, **OR**
  - A CLI agent such as **[Antigravity CLI (`agy`)](https://antigravity.google)** or **[Claude Code (`claude`)](https://docs.anthropic.com/en/docs/claude-code)**

### One-Command Global Install (Recommended — Works From ANY Folder!)

Perla installs six global CLI commands (`perla-live`, `perla`, `perla-setup`, `perla-doctor`, `perla-bridge`, `perla-dashboard`) on your `PATH`, so you can run **`perla-live` from ANY directory** on macOS, Linux, or Windows without manually activating `.venv`.

After `./install.sh` (or `.\install.ps1` / `perla-setup`) asks your preferred AI backend (**`agy`** or **`claude`**, or `auto`), **all Perla features are ON by default** (HUD, Memory, Proactive Companion, Meetings, Second-Brain RAG, Dictation, Senior SWE Mentor, Voice-First Orchestrator, plus **plain `perla-live` zero-flag auto-enable** for **BOTH** the Local Visual Control Center Dashboard on `http://127.0.0.1:7788` **AND** the Telegram Bridge whenever `TELEGRAM_BOT_TOKEN` + `TELEGRAM_ALLOWED_CHAT_ID` exist in `~/.perla/secrets.env` — opt out anytime with `--no-dashboard` / `--no-telegram-bridge`). Simply run **`perla-live`** from any folder to launch everything!

#### macOS (Apple Silicon) & Linux

```bash
git clone <your-repo-url> perla
cd perla
./install.sh          # Creates .venv, compiles macOS Swift helpers, registers global PATH commands & runs setup wizard
```

*(Pass `./install.sh --no-wizard` to skip the interactive wizard and run `perla-setup` later.)*

#### Windows 10 / 11 (PowerShell)

```powershell
winget install Gyan.FFmpeg
git clone <your-repo-url> perla
cd perla
.\install.ps1         # Creates .venv, creates %LOCALAPPDATA%\Perla\bin shims, updates User PATH & runs setup wizard
```

*(Pass `.\install.ps1 -NoWizard` to skip the interactive wizard and run `perla-setup` later.)*

#### Alternative: Isolated Global Tool Install (`pipx` / `uv tool`)

```bash
uv tool install .     # or: pipx install .
perla-setup           # Auto-provisions ~/.perla/config.yaml on first run & configures your backend
perla-live            # Works globally from ANY folder!
```

#### Manual / Developer Setup (`uv` + `--install-global`)

```bash
# macOS / Linux
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/perla-setup --install-global   # Links all 6 commands into ~/.local/bin & updates ~/.zshrc / ~/.bashrc
perla-setup                              # 60-second wizard (pick agy / claude / auto + optional features)
perla-doctor                             # Verify permissions, audio, models, HUD & global CLI
perla-live                               # Launch from ANY folder!

# Optional: remove global symlinks/shims & PATH block anytime
perla-setup --uninstall-global           # (also available via: perla-doctor --uninstall-global)
```

*(Optional manual macOS Swift helper recompilation — `./install.sh` compiles these automatically when `swiftc` is present:)*

```bash
swiftc -O ui/PerlaHUD.swift -o ui/perla-hud -framework Cocoa -framework Carbon -framework QuartzCore
swiftc -O ui/PerlaPointer.swift -o ui/perla-pointer -framework AppKit -framework QuartzCore -framework Foundation
swiftc -O ui/PerlaAEC.swift -o ui/perla-aec -framework AudioToolbox -framework CoreAudio -framework Foundation
swiftc -parse-as-library -O ui/PerlaSTT.swift -o ui/perla-stt -framework Speech -framework AVFAudio -framework Foundation
swiftc -parse-as-library -O ui/PerlaAppleLLM.swift -o ui/perla-apple-llm -framework FoundationModels -framework Foundation
swiftc -parse-as-library -O ui/PerlaMeetingAudio.swift -o ui/perla-meeting-audio -framework ScreenCaptureKit -framework AVFoundation -framework AudioToolbox -framework CoreMedia -framework CoreGraphics -framework Foundation
```

---

## Using Perla Without Any Paid Subscription (macOS & Windows)

Perla does **not** lock you into any paid AI plan. Whisper/Faster-Whisper STT, Silero VAD, Edge Neural TTS, Qwen3-TTS MLX, Kokoro ONNX, Hybrid Semantic Memory, and all ~1 ms local OS controls are **100% free**. Choose any option below on **both macOS and Windows 10/11**:

### Option 1 — Free Cloud Tiers via Standalone Streaming Brain (`~/.perla/secrets.env` + `auto` Failover)

Perla's built-in **Standalone Streaming Brain** (`perla/brain/`) talks directly to OpenAI-compatible SSE endpoints with zero external CLI PTY, zero local GPU RAM, safe local tool calling, and automatic failover (`groq` -> `gemini` -> `nvidia` -> `ollama`):

| Provider | Free Key Portal | Env / Secret Variable | Default Chat Model | Endpoint |
|---|---|---|---|---|
| **Groq** | [console.groq.com](https://console.groq.com) | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | `https://api.groq.com/openai/v1` |
| **Google Gemini AI Studio** | [aistudio.google.com](https://aistudio.google.com) | `GEMINI_API_KEY` *(or `GOOGLE_API_KEY`)* | `gemini-2.5-flash` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| **NVIDIA NIM** | [build.nvidia.com](https://build.nvidia.com) | `NVIDIA_API_KEY` | `meta/llama-3.3-70b-instruct` | `https://integrate.api.nvidia.com/v1` |
| **OpenAI-Compatible** | Any compatible host | `OPENAI_API_KEY` | `gpt-4o-mini` | `brain.base_url` in `config.yaml` |

**1. Save one or more free keys in `~/.perla/secrets.env`** *(NEVER store keys in `config.yaml`)*:

```bash
# macOS / Linux
mkdir -p ~/.perla
cat <<'EOF' > ~/.perla/secrets.env
GROQ_API_KEY="gsk_your_free_groq_key"
GEMINI_API_KEY="AIza_your_free_gemini_key"
NVIDIA_API_KEY="nvapi-your_free_nvidia_key"
EOF
chmod 600 ~/.perla/secrets.env
```

```powershell
# Windows (PowerShell) — or put the same KEY="VALUE" lines in $HOME\.perla\secrets.env
setx GROQ_API_KEY "gsk_your_free_groq_key"
setx GEMINI_API_KEY "AIza_your_free_gemini_key"
setx NVIDIA_API_KEY "nvapi-your_free_nvidia_key"
```

**2. Launch with automatic failover or a pinned provider:**

```bash
perla-live --backend auto      # Tries groq -> gemini -> nvidia -> local ollama automatically
perla-live --backend groq      # Pin Groq
perla-live --backend gemini    # Pin Google Gemini AI Studio
perla-live --backend nvidia    # Pin NVIDIA NIM
```

### Option 2 — 100% Free & Offline with macOS 26 Apple `FoundationModels` or Ollama

- **macOS 26 Native Apple `FoundationModels` (`--backend apple-fm`, Zero Download & Zero API Keys):**
  Runs 100% offline on Apple Neural Engine via Perla's native Swift helper (`ui/PerlaAppleLLM.swift` -> `ui/perla-apple-llm`), streaming deltas directly into Perla's `ClauseSplitter` -> Zero-Disk TTS with automatic 4,096-token rolling-summary rotation. Enable **Apple Intelligence** in *System Settings -> Apple Intelligence & Siri*, verify via `perla-doctor`, and launch:
  ```bash
  perla-live --backend apple-fm
  ```
  You can also add `"apple-fm"` to `brain.fallback_order` in `config.yaml` as an automatic offline fallback when available.

- **Local Ollama (macOS & Windows):**
  Run open-weight models completely offline with zero API keys and zero usage limits. Perla's Standalone Streaming Brain connects natively to local Ollama (`http://127.0.0.1:11434/v1`, default `qwen2.5:7b`):

**macOS:**
```bash
brew install ollama
ollama serve &
ollama pull qwen2.5:7b
perla-live --backend ollama
```

**Windows (PowerShell):**
```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:7b
.venv\Scripts\perla-live.exe --backend ollama
```

*(Optional: pull `qwen2.5vl:7b` for 100% offline multimodal screen vision, or override the model with `PERLA_OLLAMA_MODEL` / `PERLA_OLLAMA_VISION_MODEL`.)*

### Option 3 — Zero-LLM Local-Only Mode

Even with **no LLM backend, no subscription, and no API key at all**, Perla's ~1 ms local engine works completely locally on both macOS and Windows for:
- **Hybrid Personal Memory** (`"yaad rakhna..."`, `"mere baare mein kya yaad hai"`, `"bhool jao..."`)
- **Local "Second Brain" Folder RAG** (`"mere notes mein ..."`, `"search my notes for ..."`, `"second brain index karo"`, `~/.perla/second_brain.db`)
- **Local Pearl Visual Control Center Dashboard** (`perla-dashboard` on `http://127.0.0.1:7788`, `"dashboard kholo"`)
- **Zero-Training Custom KWS & Owner Voiceprint Lock** (`~/.perla/keywords.txt`, `~/.perla/voiceprint.npy`, `"voiceprint status"`)
- **Restart-Safe Alarms, Timers & Persistent Todos** (`~/.perla/tasks_state.json`)
- **Voice Notes** (`~/.perla/notes.md`), **File Finder**, **Media Controls**, **Weather / Clock / Date / Battery**
- **System Toggles & Window Tiling** (`"dark mode on"`, `"brightness up"`, `"window left half"`, `"volume up"`)
- **Composable Voice Routines** (`"study time"`, `"work start"`, `"break time"`, `~/.perla/routines.yaml`)
- **Zero-OAuth Google Calendar `.ics` Queries**, **Voice Self-Diagnostics**, and **Consent-First Meeting Recording** (local heuristic summary fallback)

---

## Custom Open-Source Hinglish Voice & Ears Models (Apple Silicon MLX)

Perla ships with custom fine-tuned open-source Hinglish speech models and training data published publicly on Hugging Face, quantized for **Apple Silicon MLX** for fast, 100% offline speech synthesis and recognition:

| Asset | Hugging Face Repo | Base / Composition | Local MLX Builds | Key Results & Runtime Hardening |
|---|---|---|---|---|
| **Perla Voice v4 (Cute Swara Edition — TTS)** | [`ramanprasad/perla-qwen3-tts-0.6b-hinglish`](https://huggingface.co/ramanprasad/perla-qwen3-tts-0.6b-hinglish) | `Qwen3-TTS-12Hz-0.6B-Base` fine-tuned for natural expressive Hinglish & English conversation and long-form teaching | **8-bit MLX** & **4-bit MLX** (100% offline) | **8-bit:** `TTFA ~245ms`, `RTF ~0.49x` · **4-bit:** `TTFA ~221ms`, `RTF ~0.43x` (>2× real-time); Dual-Script Roman-Hinglish pre-processor, **28 Hinglish homograph disambiguators** + speech entity normalizer, proportional **anti-loop `max_tokens` cap**, and **MLX-safe post-synthesis idle-window prefetch** |
| **Perla Voice v4 Dataset (Open-Source)** | [`ramanprasad/perla-hinglish-cute-swara-tts-v4`](https://huggingface.co/datasets/ramanprasad/perla-hinglish-cute-swara-tts-v4) | **3,848 train + 95 val** studio-cleaned **24 kHz Parquet** audio-text clips | Open Parquet dataset | Reproducible fine-tuning dataset powering Perla Voice v4 Cute Swara Edition |
| **Perla Ears v1 (STT)** | [`ramanprasad/perla-whisper-large-v3-turbo-hinglish`](https://huggingface.co/ramanprasad/perla-whisper-large-v3-turbo-hinglish) | `openai/whisper-large-v3-turbo` — LoRA fine-tuned on 4,286 Indian developer tech-Hinglish + English + Perla voice command clips with room-noise augmentation | **4-bit MLX** (~442 MB, 3.6× smaller than FP16) | Held-out `MUCS-Hinglish` WER improved **86.40% -> 42.15% (+44.25 pts)**; clean pure Roman Hinglish output (no Devanagari mangling of tech terms like Python, Docker, ML, binary search) & zero English catastrophic forgetting |

### Hinglish Speech Intelligence, Anti-Loop & TUI Stdio Hardening

- **Dual-Script Roman-Hinglish Pre-Processor & 28 Homograph Disambiguators**: Enable `tts.qwen3_dual_script_hinglish: true` (or `PERLA_QWEN3_DUAL_SCRIPT_HINGLISH=true`) so your terminal, console, and HUD captions stay **100% Roman Hinglish** while Perla's synthesizer receives clean dual-script Hindi + English text under the hood — enhanced by **28 context-aware Hinglish homograph disambiguators** (e.g., distinguishing English vs Hindi readings of words like *bus/bas*, *par*, *kal*, *hum*, *ab*, *log*, *tab*, *main*) and a **speech entity normalizer** (versions, ratios, currencies, units, dates, and code-adjacent tokens).
- **Proportional Anti-Loop `max_tokens` Cap & MLX-Safe Idle-Window Prefetch**: Bounds Qwen3-TTS generation tokens proportionally to input text length to prevent runaway audio loops, and prefetches upcoming tour/reply audio strictly during post-synthesis MLX idle windows (preventing concurrent Metal command-buffer races).
- **Hardened Local MLX Whisper & Thread-Safe Stdio Guard (`perla/utils/stdio_guard.py`)**: Wraps MLX/Transformers/tqdm model loads and inference inside a refcounted thread-local stdout/stderr proxy so noisy library logs or progress bars never corrupt live `agy`/`claude` PTY/TUI screens.

### Enabling Local Hinglish Voice & Ears (`~/.perla/secrets.env` or `config.yaml`)

Both `~/.perla/secrets.env` overrides (`PERLA_STT_MODEL`, `PERLA_VOICEPRINT_ENABLED`, `PERLA_VOICEPRINT_THRESHOLD`, `PERLA_TTS_ENGINE`, `PERLA_QWEN3_*`) and `config.yaml` model paths support **automatic `~/` tilde path expansion**. Place your local MLX model folders under `~/.perla/models/` (or point directly to a Hugging Face repo ID) and activate via `~/.perla/secrets.env`:

```bash
# ~/.perla/secrets.env (chmod 600) — local overrides without modifying tracked config.yaml
PERLA_TTS_ENGINE="qwen3"
PERLA_QWEN3_MODEL="~/.perla/models/perla-qwen3-tts-0.6b-hinglish-4bit"   # or 8bit build
PERLA_QWEN3_VOICE="perla"
PERLA_QWEN3_DUAL_SCRIPT_HINGLISH="true"
PERLA_QWEN3_STREAMING_INTERVAL="0.5"

PERLA_STT_MODEL="~/.perla/models/perla-whisper-large-v3-turbo-hinglish-4bit"
PERLA_VOICEPRINT_ENABLED="true"
PERLA_VOICEPRINT_THRESHOLD="0.72"
```

Or configure the equivalent keys directly in `config.yaml`:

```yaml
stt:
  model: "~/.perla/models/perla-whisper-large-v3-turbo-hinglish-4bit"

tts:
  engine: "qwen3"
  qwen3_model: "~/.perla/models/perla-qwen3-tts-0.6b-hinglish-4bit"
  qwen3_voice: "perla"
  qwen3_dual_script_hinglish: true
  qwen3_streaming_interval: 0.5
```

---

## CLI Modes & Flags

Perla installs six CLI entrypoints (`perla`, `perla-setup`, `perla-live`, `perla-doctor`, `perla-bridge`, and `perla-dashboard`):

### `perla-live` (alias: `perla`)

```bash
# Launch with ALL features ON by default using your configured backend (agy / claude)
# Zero-flag auto-enable: starts BOTH localhost Dashboard (127.0.0.1:7788) AND Telegram Bridge
# automatically whenever TELEGRAM_BOT_TOKEN + TELEGRAM_ALLOWED_CHAT_ID exist in ~/.perla/secrets.env
perla-live

# Live Interactive PTY Wrapper (explicit backend override)
perla-live --backend agy        # Default from config.yaml
perla-live --backend claude     # Wraps Claude Code + native JSONL session watcher

# Standalone Streaming Brain (auto-failover or pinned provider)
perla-live --backend auto
perla-live --backend groq       # or: gemini | nvidia | ollama | apple-fm | openai-compat

# Headless Menu-Bar / System-Tray Mode (no terminal PTY attached; uses Standalone Brain)
perla-live --headless
perla-live --headless --backend auto

# Local Pearl Control Center Dashboard & Telegram phone bridge overrides (both auto-enabled on plain `perla-live`)
perla-live --no-dashboard            # Opt out of localhost dashboard (127.0.0.1:7788) for a one-off run
perla-live --dashboard               # Explicitly enable localhost dashboard (127.0.0.1:7788)
perla-live --no-telegram-bridge      # Opt out of Telegram phone bridge even when secrets exist in ~/.perla/secrets.env
perla-live --telegram-bridge         # Explicitly enable Telegram phone bridge

# HUD position, disable HUD, or custom config path
perla-live --position bottom-right   # top-right | right-center | bottom-right | top-left | left-center | bottom-left
perla-live --no-ui
perla-live --config /path/to/config.yaml
```

### `perla-dashboard` (Local Pearl Visual Control Center)

```bash
# Start strictly localhost-only Control Center on http://127.0.0.1:7788 (never 0.0.0.0)
perla-dashboard
perla-dashboard --open               # Start and launch in your default browser
perla-dashboard --port 7799 --open   # Custom localhost port
perla-dashboard --config /path/to/config.yaml
```

### `perla-bridge` (Standalone Telegram Phone Bridge)

```bash
# Run the private single-user Telegram text & voice bridge without opening a mic/HUD
perla-bridge
perla-bridge --config /path/to/config.yaml
```

### `perla-doctor` (Diagnostics, Voiceprint, Second Brain RAG, MCP Setup & Opt-In Autostart)

```bash
# Full 19-check readiness & latency report (permissions, audio, STT/VAD/TTS, KWS/Voiceprint, Smart Turn, RAG, HUD, memory, MCP, bridge & logs)
perla-doctor
perla-doctor --json
perla-doctor --no-screen-check

# Zero-Friction Neural Voice Pack (~55.9 MB, SHA-256 verified -> ~/.perla/models/, auto-discovered)
# Installs: streaming KWS Zipformer (~17.6 MB), 3D-Speaker CAM++ voiceprint (~29.6 MB), Smart Turn v3.2 INT8 (~8.7 MB)
perla-doctor --setup-models                        # Download & verify all 3 models (idempotent)
perla-doctor --setup-models kws smart-turn         # Download specific model(s) only
perla-doctor --setup-models --force                # Force re-download & re-verify
# Optional Python runtime for sherpa-onnx KWS + CAM++ voiceprint (Smart Turn already runs on core onnxruntime):
uv pip install -e ".[neural]"                      # or: pip install -e ".[neural]"

# Multi-User Voiceprint Lock: record 6×5s live-AEC local voice samples (~/.perla/voiceprints/<name>.npy)
perla-doctor --enroll-voice                        # Enrolls default owner profile
perla-doctor --enroll-voice --name alice           # Adds another authorized speaker
perla-doctor --list-voiceprints                    # Lists enrolled speakers & auto-learn stats
perla-doctor --clear-voiceprint --name alice       # Removes one speaker (omit --name to clear all)

# Universal Terminal & Build Hook Copilot (opt-in zsh / bash / PowerShell hooks)
perla-doctor --install-shell-hook
perla-doctor --uninstall-shell-hook

# Local Second-Brain Folder RAG: register folder in config.yaml and incrementally index it
perla-doctor --index-folder ~/Documents/Notes

# Opt-in starter MCP server templates (~/.perla/mcp_servers.json, preserves existing entries)
perla-doctor --setup-mcp google mac
perla-doctor --setup-mcp google-calendar duckduckgo playwright

# Opt-in login autostart (macOS LaunchAgent ~/Library/LaunchAgents/com.perla.assistant.plist
# or Windows Startup PerlaAssistant.vbs launching `perla-live --headless`)
perla-doctor --install-autostart
perla-doctor --uninstall-autostart
```

---

## Feature Guide

### 1. Personal Hybrid Semantic Memory (`~/.perla/memory/`)

- **Human-Readable Markdown + SQLite Hybrid Index**: Stores long-term facts in `MEMORY.md`, editable profile details in `USER.md` (unfilled placeholders are ignored automatically), daily logs in `daily/YYYY-MM-DD.md`, and a stdlib SQLite `memory.db` combining **`FTS5` BM25** + persisted bilingual Hinglish↔English concept/trigram cosine vectors (`memory_vectors`) via **Reciprocal Rank Fusion (RRF)**.
- **Cross-Language Recall**: Saving `"Yaad rakhna mujhe subah 10 baje se pehle meetings pasand nahi"` surfaces automatically when you ask `"Schedule a 9am call"` (<3 ms prompt auto-injection).
- **Secret Refusal Guard**: Automatically refuses to save passwords, OTPs, API keys, access tokens, card numbers, CVVs, or PINs into memory.

### 2. Everyday OS Mastery, Persistent Alarms/Todos, Weather & Voice Routines

- **Instant Local Controls (~1 ms)**: App launching, window tiling, dark/light mode, brightness, volume, Do Not Disturb, browser tab/scroll/zoom actions, Spotify/Apple Music/system media controls, Spotlight (`mdfind`) / Windows local file search, clock/date/battery, and zero-API-key **Open-Meteo** weather (`weather.default_city`).
- **SafetyGate + Dry-Run Mode**: Risky actions (`lock screen`, send, delete, pay, password, sudo) require explicit `"confirm"`; say `"dry run on"` / `"dry run off"` to preview desktop actions without touching mouse/keyboard.
- **Restart-Safe Alarms, Timers & Persistent Todos (`~/.perla/tasks_state.json`)**: Duration timers, clock-time alarms (`"kal subah 8 baje alarm lagao"`), and numbered todos persist atomically and automatically re-arm future alarms across restarts. Voice notes append cleanly to `~/.perla/notes.md`.
- **Composable Voice Routines (`~/.perla/routines.yaml`)**: Built-in multi-step workflows — `"study time"` / `"padhai shuru karo"` (Study mode + 25-min Pomodoro), `"work start"` / `"kaam shuru karo"` (Brief mode + VS Code & Chrome + battery/todo summary), and `"break time"` / `"relax mode"` (Normal mode + 5-min break timer) — extensible via custom YAML.

### 3. YouTube, Webpage & Privacy-Guarded Vision + Document Reader + Rewrite + Auto Persona

- **Instant Active Context (~30 ms)**: Reads frontmost app, browser tab title/URL (Chrome, Arc, Safari, Brave, Edge on macOS & Windows UIA), and selected text or clipboard fallback without taking a screenshot.
- **Deep Webpage & YouTube Reader**: Pure-stdlib extraction of YouTube captions (`watch?v=`, `youtu.be/`, `shorts/`) with title/URL fallback and boilerplate-stripped webpage articles — automatically blocking banking, password-manager, auth, checkout, and `localhost` URLs.
- **Privacy-Guarded Multimodal Vision**: Runs a strict **Vision Privacy Guard** *before* capturing any pixel — refusing 1Password, Bitwarden, Keychain Access, Passwords, KeePass, incognito/private windows, and banking/OTP/login/checkout screens. In Standalone Brain mode, downscales the active window to ≤1280px JPEG (q82) and streams answers via **Gemini** (`gemini-2.5-flash`) -> **NVIDIA** (`qwen/qwen2.5-vl-72b-instruct`) -> **Groq** (`meta-llama/llama-4-scout-17b-16e-instruct`) -> **Ollama** (`qwen2.5vl:7b`).
- **Zero-Heavy-Dep Local Document Reader**: Reads active or clipboard-referenced **PDF**, **PPTX**, **XLSX**, **CSV/TSV** (with automatic numeric min/max/sum/mean stats), and text/code files using pure-stdlib XML/ZIP/CSV parsers (with optional `pypdf`/`fitz`/`openpyxl`/`python-pptx`/`pdftotext` upgrades). Refuses `.env`, `secrets.env`, `.pem`, `.key`, and credential files.
- **Draft-First Rewrite & Auto App-Aware Persona**: `"isko polite banao"` / `"rewrite this formally"` returns copy-ready text and never auto-sends. In `Normal` mode (`conversation.auto_persona: true`), Perla adapts tone to your frontmost app (**Coding**: VS Code/Cursor/Terminal -> concise & technical; **Study**: Obsidian/Notion/Preview/Anki -> clear Hinglish/English; **Communication**: Mail/Slack/WhatsApp/Discord -> polite & draft-first). Explicit modes (`Brief`, `Study`, `Focus`) always override `auto_persona`.

### 4. Google Calendar Sync & Built-In MCP Tool Servers

- **10-Second Zero-OAuth Google Calendar Sync**: Paste your private Google Calendar iCal `.ics` URL (Google Calendar -> Settings -> *Secret address in iCal format*) into `~/.perla/secrets.env` *(never `config.yaml`)*:
  ```bash
  echo 'GOOGLE_CALENDAR_ICS_URL="https://calendar.google.com/calendar/ical/.../private-.../basic.ics"' >> ~/.perla/secrets.env
  ```
  Powers `"aaj ki meetings batao"` / `"google calendar check karo"`, Morning Briefing, and 5-minute pre-meeting nudges.
- **Built-In MCP `stdio` Client (`~/.perla/mcp_servers.json`)**: Pure-stdlib JSON-RPC 2.0 client (`perla/mcp/`) with automatic **SafetyGate write-locks** (read tools like `list_*`, `get_*`, `search_*`, `read_*` run hands-free; mutating tools like `send_*`, `delete_*`, `create_*`, `update_*` require explicit confirmation).
- **One-Command Opt-In Templates**:
  ```bash
  perla-doctor --setup-mcp google mac   # Adds google-calendar, gmail, google-drive + apple-calendar, apple-reminders, apple-notes, apple-mail
  ```
  Individual presets also include `obsidian`, `github`, `duckduckgo`, and `playwright`. Templates are added with `"disabled": true` so you enable only what you want.
- **Safe Browser Action Agent (`perla-doctor --setup-mcp playwright`, 3-Layer Confirm-Before-Submit HITL)**:
  - **Layer 1 (Sandboxed Profile + SSRF/URL Guard)**: Launches `@playwright/mcp@latest --isolated` (ephemeral Chromium profile with zero personal cookies/passwords) and blocks banking, password-manager, auth, checkout, `localhost`, RFC1918, and link-local URLs before navigation.
  - **Layer 2 (Semantic Risk Classifier + Prompt-Injection Sanitizer + CAPTCHA/MFA Handoff)**: Hard-blocks arbitrary JS (`browser_evaluate`/`browser_run_code`) and credential/CVV/card/OTP typing; neutralizes indirect prompt-injection payloads from Accessibility Tree snapshots; and hands off CAPTCHA/MFA screens politely to the user instead of attempting to bypass them.
  - **Layer 3 (Intent-Binding 15s Fail-Closed Voice + HUD HITL Gate)**: High-stakes actions (Submit, Pay, Checkout, Order, Delete, Send, Publish, Merge, Upload, Login, Enter submit) pause and require explicit spoken `"confirm"` / `"approve"` within 15 seconds (failing closed on `"cancel"` / `"nahi"` / `"ruko"` / timeout), and remain strictly excluded from Telegram remote tools.

### 5. Respectful Proactive Companion (`proactive:` in `config.yaml`)

- **Call & DND Silence Gates**: Checks macOS Focus/DND, Windows Focus Assist, Perla Focus mode, and active calls (`Zoom`, `Google Meet`, `Microsoft Teams`, `FaceTime`, `Discord`, `Webex`, `Slack Huddle`) — automatically degrading to a quiet HUD pill instead of speaking over you (or suppressing completely when muted).
- **Morning Briefing**: Once per day after `morning_start_hour` (default `7`) or on voice command — summarizes weather, top todos, reminders, and Google Calendar events.
- **Pre-Meeting Nudges, Break Coach & Follow-Ups**: 5-minute pre-meeting nudges, 90-minute deep-work break coach, and persistent natural follow-ups (`"shaam ko yaad dilana..."`, `"follow up later..."`, saved in `~/.perla/proactive_state.json`).

### 6. Consent-First Local Meeting Copilot (`meetings:` in `config.yaml`)

- **Strict Consent Rule**: Perla **NEVER** auto-records silently. When a meeting app is detected, Perla may only show a non-intrusive suggestion; recording starts strictly on an explicit voice command (`"meeting record karo"` / `"start meeting recording"`).
- **System Audio + Local Transcripts**: Captures system audio via macOS **ScreenCaptureKit** (`ui/perla-meeting-audio`) or Windows WASAPI loopback / mic fallback, transcribes in chunks, and on `"meeting stop karo"` writes timestamped Markdown with **Summary**, **Decisions**, and **Action Items** to `~/.perla/meetings/YYYY-MM-DD-<slug>.md`.
- **One-Voice-Command Todo Sync**: Say `"action items add karo"` / `"add meeting action items"` to push extracted action items straight into your persistent todos.

### 7. Private Zero-Port Telegram Phone Bridge ("Perla Anywhere")

Message or send voice notes to your computer's Perla from your phone with **zero open ports** (outbound HTTPS long-polling), strict single-user `chat_id` whitelist, and **Remote SafetyGate** (blocks shell commands, screen lock, shutdown/reboot, destructive deletes, and remote GUI clicks/typing):

```bash
# 1. Add BotFather token & your numeric Telegram chat ID to ~/.perla/secrets.env (NEVER config.yaml)
cat <<'EOF' >> ~/.perla/secrets.env
TELEGRAM_BOT_TOKEN="123456789:your_botfather_token"
TELEGRAM_ALLOWED_CHAT_ID="your_numeric_chat_id"
EOF

# 2. Run standalone OR alongside perla-live
perla-bridge
# or:
perla-live --backend auto --telegram-bridge
```

Supports text queries, `.ogg` Opus voice notes (decoded via `ffmpeg` -> STT -> optional Edge-TTS Opus voice replies when `bridge.telegram.voice_replies: true`), and **V3-2 Telegram Superpowers**:

- **Live `agy` & `claude` PTY Routing + Interactive Inline Controls (V4-2 / PR #1)**: Remote Telegram turns route directly into your live running **`agy`** or **`claude`** PTY session and send the final reply straight back to Telegram (with zero laptop speaker TTS leak, and `ClaudeTranscriptWatcher` scoped strictly to Perla's own session). Supports inline approval keyboards (`RemoteApprovalBroker`), `/mission` async tasks, `/capture` multi-intent Hinglish/English voice/text PKM triage into `~/.perla/vault/daily/YYYY-MM-DD.md` + Second Brain + todos + memory, and `/quiz` / `/radar` / `/roast` Mentor workflows.
- **Phone Photo Vision/OCR & Document Q&A**: Send any phone photo (≤10 MB, analyzed via `VisionClient` with optional `"yaad rakhna"` / `"todo add"` caption actions) or document (≤15 MB: PDF, PPTX, XLSX, CSV/TSV, Markdown, JSON, code, or `.png`/`.jpg`/`.webp` images — extracted locally via `read_local_document()` and answered via `agy` -> free `StandaloneBrain` fallback; temp files are always deleted immediately).
- **Fail-Closed Laptop-to-Phone File Delivery (`sendDocument`)**: Ask naturally in English or Hinglish (`"send file resume.pdf"`, `"mera resume pdf bhej do"`, `"document bhej do invoice"`) to fetch matching files from `bridge.telegram.send_file_allowed_dirs` (`~/Documents`, `~/Desktop`, `~/Downloads`) and configured `rag.folders`. Enforces strict symlink containment, a 45 MB cap, and hard-blocks `~/.perla`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `.env`, `secrets.env`, `.pem`/`.key`/`.p12`, `.db`/`.sqlite`, and `.npy`.
- **Personal Natural-Language Recurring Automations (`~/.perla/automations.json`)**: Create, list, pause, resume, or delete daily/weekly schedules from Telegram or desktop voice (e.g., `"har roz subah 9 baje weather aur todos telegram par bhej dena"`, `"every friday at 6 pm send my pending todos on telegram"`, `"har monday subah 10 baje weekly review yaad dilana"`, `"mere automations batao"`). Managed live in the Dashboard **Personal Automations** card and protected by `Remote SafetyGate`.
- **Multi-Session Watcher & Prompt Router (`agy` & `claude`)**: List recent `agy` and `claude` sessions (`"sessions batao"` / `"list sessions"`), watch any session for live redacted reply pushes to Telegram + HUD (`"watch session 2"` / `"session 2 ko watch karo"`), summarize its latest status (`"session status"` / `"summarize session 2"`), unwatch (`"unwatch session"`), or route follow-up prompts directly (`"session 2 ko bolo run pytest"`, `"watched session ko bolo status check karo"`, `"ask session 1 ..."` — strictly enforced by `Remote SafetyGate` on Telegram and visible in the Dashboard **Sessions Watcher** card).
- **Category-Pinned Telegram Sessions (`/study`, `/cat`, `/sessions`)**: Keep your main daily conversation context lean by pinning dedicated long-running sessions per category (for example, `/study pin <session_id or title>` for interview prep, or `/cat pin work <ref>` for work projects). Send follow-up prompts directly to a pinned session with `/study <prompt>` or `/cat <category> <prompt>`, check mappings via `/cat list`, and list sessions alongside native copy-pasteable resume commands (`agy --resume <id>` / `claude --resume <id>`) via `/sessions` and `/sessions pinned`.

### 8. Voice Self-Diagnostics

Say `"diagnostics chalao"`, `"audio check karo"`, or `"run diagnostics"` anytime to run `perla-doctor` checks safely in-process and hear a concise spoken health summary of your mic, VAD, STT, TTS, and HUD.

### 9. Zero-Training Custom KWS (`sherpa-onnx`), Owner Voiceprint Lock & Model Provisioner (V2-1 / V3-1)

- **1-Command Neural Voice Pack (`perla-doctor --setup-models`, ~55.9 MB, SHA-256 Verified)**: Automatically downloads, SHA-256 verifies, and extracts all three local neural models into `~/.perla/models/` (auto-discovered by `SherpaKWSDetector`, `OwnerVoiceprintVerifier`, and `SmartTurnDetector` even when `config.yaml` model paths are `null` — or click **Activate Neural Pack** in the Dashboard **Neural Voice Models** card). Install optional `sherpa-onnx` + `sentencepiece` via `pip install -e ".[neural]"` (`uv pip install -e ".[neural]"`).
- **Plain-Text Custom Keywords (`~/.perla/keywords.txt`) + Automatic BPE Compiler**: With `wake.kws_engine: "auto"` (or `"sherpa"`), Perla uses `sherpa-onnx` streaming keyword spotting when installed alongside a transducer model directory (`wake.sherpa_kws_model_dir` or auto-discovered `~/.perla/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01`), automatically compiling plain-text phrases (`Hey Perla`, `Perla sleep`, `Stop Perla`) into SentencePiece BPE tokens (`bpe.model` / `tokens.txt`), and gracefully falling back to `openWakeWord` or Silero VAD + Whisper. Edit `~/.perla/keywords.txt` with one phrase per line and optional `| wake`, `| sleep`, or `| stop` action overrides — zero model retraining needed.
- **100% Local Multi-User Voiceprint Lock + AEC Enrollment + Drift-Guarded Auto-Learn (`~/.perla/voiceprints/<name>.npy`)**: Stops TV, YouTube, or unapproved voices from hijacking Perla while allowing multiple enrolled people on the same machine. Enrolls through the live hardware AEC capture path (6×5s samples) so stored centroids match live mic timbre, supports mixed-engine **3D-Speaker CAM++ ONNX** + zero-dep pure-NumPy **DSP MFCC/pitch** profiles, automatically migrates a legacy `~/.perla/voiceprint.npy` once, and optionally refines each person's centroid via drift-guarded EMA auto-learn (`_anchor.npy`):
  ```bash
  perla-doctor --enroll-voice --name owner   # Records 6×5s live-AEC samples -> ~/.perla/voiceprints/owner.npy (0600)
  perla-doctor --list-voiceprints            # Lists enrolled speakers, sample counts & auto-learn counts
  perla-doctor --clear-voiceprint --name owner
  ```
  Set `wake.voiceprint_enabled: true` in `config.yaml` (hot-reloaded, default threshold `0.72`) to enforce gating, or say `"voiceprint status"` / `"main kaun hoon"` / `"who am i"` anytime.

### 10. Acoustic Semantic Smart Turn (V2-2)

- **Natural Turn-Taking Without Mid-Thought Cutoffs (`stt.smart_turn_*`)**: Primary path runs a `pipecat-ai/smart-turn` **INT8 ONNX** model (`stt.smart_turn_model_path`) on trailing ≤8s audio (Whisper-compatible 80-bin log-mel or raw waveform) to predict turn completion probability.
- **Zero-Dependency Hinglish & English Prosody Fallback**: Even with no ONNX model downloaded, `SmartTurnDetector` (`stt.smart_turn_enabled: true`, `stt.smart_turn_threshold: 0.55`) combines trailing 1.2s acoustic cues (energy falloff, pause ratio, voiced F0 pitch contour slope) with Hinglish/English linguistic completeness cues — cutting latency for crisp finished commands while patiently holding the floor when you pause mid-thought (`"aur..."`, `"matlab..."`, `"because..."`, or rising pitch).

### 11. Local Pearl Visual Control Center Dashboard (V2-3)

- **Zero-Dependency Localhost-Only Pearl UI (`http://127.0.0.1:7788`)**: Launch standalone via `perla-dashboard --open`, alongside voice via `perla-live --dashboard`, or by voice (`"dashboard kholo"` / `"open dashboard"`).
- **Hardened Loopback Security**: Strictly binds to `127.0.0.1` (never `0.0.0.0`), validates `Host` and `Origin` headers on every request, requires a per-process `X-Perla-CSRF` header on all mutations, enforces path-traversal rejection on meeting reads, blocks secrets in memory edits, and keeps `~/.perla/secrets.env` (`0600`) **strictly write-only** (HTTP GET returns only `Configured` / `Not set` — raw secret values are never exposed).
- **All-in-One Control Tabs (Dark / Light Pearl Theme)**:
  - **Overview & Health** — Live SSE heartbeat (`workers_active` + subsystem status), latency summary, **Live Workers** panel (`/api/workers*`, CSRF-locked **Cancel** & **Cancel All**), and inline **Second Brain** offline search & one-click re-index.
  - **Personal Memory** — View, search, and edit `USER.md` & `MEMORY.md` with secret refusal guard.
  - **Reminders & Todos** — Full CRUD over persistent `~/.perla/tasks_state.json`.
  - **MCP & Write-Locks** — One-click `google` / `mac` preset templates and server enable/disable toggles.
  - **Meeting Transcripts** — Browse and read saved Markdown transcripts from `~/.perla/meetings/`.
  - **Secrets Setup** — Write-only `0600` setup for Groq, Gemini, NVIDIA, Google Calendar `.ics`, and Telegram credentials.
  - **Voiceprint & Routines** — Inspect or clear owner voiceprint and review voice routines.

### 12. Local "Second Brain" Folder RAG (V2-4)

- **Incremental Local Knowledge Search (`~/.perla/second_brain.db`)**: Index any local notes or project folder with one command:
  ```bash
  perla-doctor --index-folder ~/Documents/Notes
  ```
  Powered by pure-stdlib SQLite (`PRAGMA journal_mode=WAL`) combining **`FTS5` BM25** lexical search + bilingual Hinglish↔English sparse vectors via **Reciprocal Rank Fusion (RRF)**, returning concise grounded snippets with exact file paths and heading/slide/sheet citations.
- **Multi-Format + Background Auto-Sync**: Indexes **PDF, PPTX, XLSX, CSV/TSV, Markdown, RST, TXT, JSON/YAML, and Code** (`.py`, `.js`, `.ts`, `.swift`, `.go`, `.rs`), automatically skipping unchanged files via `mtime_ns` + `size_bytes` + SHA content hash and pruning deleted files. Background watcher uses `watchfiles` if installed or falls back to lightweight mtime polling (`rag.poll_interval_seconds: 30.0`).
- **Strict Symlink Root-Containment & Secret Exclusion**: Enforces folder root-containment on file symlinks (blocking escapes outside configured folders), skips heavy/junk directories (`.git`, `.venv`, `node_modules`, `__pycache__`), caps file/chunk/index size (`max_file_mb: 5`, `max_chunks_per_file: 40`, `max_files: 5000`), and strictly excludes `.env`, `secrets.env`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `.netrc`, and private key files.
- **Voice, Dashboard & Brain Tool Integration**: Query hands-free via `"mere notes mein ..."`, `"search my notes for ..."`, or `"second brain index karo"`; search visually in the Dashboard; or let the Standalone Streaming Brain call its built-in `search_second_brain` tool automatically.

### 13. Mute/Unmute Hardware Mic-Release Privacy & Wake Recovery

- **True Hardware Mic Release on Mute**: Pressing **`⌥⇧M`** *(macOS)* / **`Ctrl+Shift+M`** *(Windows)*, saying `"Mute Perla"`, or clicking Mute in the menu bar stops `AudioCapture` cleanly — dropping capture CPU to **`0%`** and turning the macOS orange microphone indicator dot **OFF**.
- **Instant Wake Recovery on Unmute & Push-to-Talk**: Unmuting (or triggering Push-to-Talk **`⌥Space`** / **`Ctrl+Shift+Space`** while muted) clears stale speaking/audio flags, resets streaming Silero VAD & KWS decoders, and starts a fresh `AudioCapture` stream so `"Hey Perla"` wakes immediately on the first utterance.
- **5-Second Capture Stall Auto-Heal Watchdog**: If the OS audio stream or AEC helper ever stalls silently for >5 seconds in standby (e.g., after sleep/wake or Bluetooth route switching), Perla automatically restarts `AudioCapture` (rate-limited) with zero manual intervention.

### 14. Perla Flow Dictation (V4-1)

- **Push-to-Dictate Anywhere (`⌥D` macOS / `Alt+Shift+D` Windows)**: Dictate directly into any focused input (VS Code, Terminal, Slack, Gmail, Docs, browser) with app-aware formatting, custom vocabulary (`~/.perla/dictionary.json`), atomic clipboard preservation, and one-command undo (`"undo dictation"`).
- **Fail-Closed Secure-Field Guard**: Refuses to inject into password or secure text fields (`AXSecureTextField` / `IsSecureEventInputEnabled` on macOS, Win32 `EM_GETPASSWORDCHAR` on Windows) and suppresses clipboard-history recording during injection.

### 15. Universal Terminal & Build Hook Copilot (V4-4)

- **Opt-In Shell Hooks (`perla-doctor --install-shell-hook`)**: Supports `zsh`, `bash`, and `PowerShell` with source-side & read-side secret scrubbing, recording failed builds and long-running commands locally.
- **Proactive Alerts & Telegram Quick Actions**: Surfaces build failures, completed long commands, low battery, and end-of-day uncommitted git repos — with one-tap Telegram `[Explain Error 🔍]` and `[Send to agy 🚀]` inline buttons.

### 16. Senior SWE Mentor Engine (Phases 1–3)

- **FSRS-6 Spaced Repetition & 5-YoE Skill DAG (`~/.perla/mentor.db`)**: Pure-Python FSRS-6 scheduler (21 weights, SQLite WAL + FTS5) across 8 engineering pillars and 44 Senior SWE concepts with sticky Hinglish memory tricks, Hybrid Elo mastery scoring, and upstream prerequisite root-gap detection.
- **Voice Study/Drill, Telegram Quizzes & Obsidian Vault Sync**: Practice hands-free in `study` or `drill` voice modes, run 60-second Telegram inline-button micro-quizzes (`/quiz`, `/radar`), auto-sync review notes to `~/.perla/vault/mentor/`, and turn repeated terminal build friction (`>=3` hits in 7 days) into targeted revision cards.
- **5-YoE Code Review Roast & Offline Weakness Radar**: Copy code and say `"code roast karo"` (or send `/roast <code>` on Telegram) for a senior-level bug/scale/security roast with fail-closed secret/privacy guards, and track all 8 pillars visually in the Dashboard's **100% offline SVG Weakness Radar**.

### 17. Focus Guardian (Opt-In)

- **Distraction Nudges & Daily Focus Score (`focus_guardian.enabled: true`)**: Monitors the frontmost app and active browser tab (never penalized by background tabs) against configurable distracting sites (`youtube`, `instagram`, `netflix`, `reddit`, `x.com`, etc. with word-boundary matching so work domains like `dropbox.com` or `linux.com` are never falsely flagged).
- **Respectful Gates & Live Hot-Reload**: Respects active calls (Zoom/Meet/Teams), DND/Focus Assist, mute (zero phantom nudge counting), and `follow_up=False` (never opens the mic over video audio). Ask `"focus score"` or `"aaj ka focus"` anytime (`~/.perla/focus_stats.json`, `0600`).

### 18. Voice Upgrade (Waves 1–3) & Multi-Engine Neural TTS

- **Dynamic Hinglish Prosody & Pronunciation**: Context-aware prosody (`question` / `empathy` / `upbeat`) plus 40 curated Roman-Hindi pronunciation fixes so Hinglish replies sound natural instead of flat or robotic.
- **Gapless Audio DSP**: Real-time trailing-silence trimming, 9 ms cosine edge fades and chunk crossfading, and punctuation-aware inter-clause pauses eliminate audible clicks and choppy gaps between streaming TTS chunks.
- **12 Intent-Bucketed Normalized Backchannels**: Zero-latency loudness-normalized Hinglish backchannels grouped across 12 conversational intents — now also active during live **`agy`** and **`claude`** PTY turns while your agent thinks.
- **Offline & Cloud Neural Voice Engines**:
  - **Chatterbox Multilingual MLX (`tts.engine: "chatterbox"`)**: 100% free offline Apple Silicon multilingual neural TTS supporting 10-second zero-shot voice cloning via `~/.perla/voice_ref.wav` and automatic idle model unloading to reclaim unified memory.
  - **True Chunk-Streaming Qwen3-TTS — Perla Voice v4 (`tts.engine: "qwen3"`)**: 100% offline Apple Silicon MLX synthesis with true chunk streaming (`qwen3_streaming_interval: 0.5`), automatic model reload after idle unload, Dual-Script Roman-Hinglish pre-processor (`qwen3_dual_script_hinglish: true`), **28 Hinglish homograph disambiguators + speech entity normalizer**, proportional **anti-loop `max_tokens` cap**, MLX-safe post-synthesis **idle-window prefetch**, and `perla/utils/stdio_guard.py` PTY/TUI protection. Pairs with **[Perla Voice v4 (Cute Swara Edition)](https://huggingface.co/ramanprasad/perla-qwen3-tts-0.6b-hinglish)** (8-bit: `TTFA ~245ms`, `RTF ~0.49x`; 4-bit: `TTFA ~221ms`, `RTF ~0.43x`; open dataset [`ramanprasad/perla-hinglish-cute-swara-tts-v4`](https://huggingface.co/datasets/ramanprasad/perla-hinglish-cute-swara-tts-v4)).
  - **Kokoro Multi-Lang Hindi (`tts.engine: "kokoro"`)**: Lightweight offline ONNX voices including Hindi presets `hf_alpha` and `hf_beta`.
  - **Sarvam AI Bulbul (`tts.engine: "sarvam"`, optional)**: High-naturalness Indian voice synthesis via `SARVAM_API_KEY` in `~/.perla/secrets.env`, with instant silent failover to Edge-TTS if rate-limited or offline.

### 19. Perla Voice-First Orchestrator (Phase 1 & 2)

- **Non-Blocking `WorkerPool`**: Runs up to **4 concurrent background workers** (`perla/orchestrator/pool.py`) while keeping voice chat responsive, enforcing per-repo write-lock serialization so parallel edits never collide in the same repository, and performing full process-tree cancellation on abort.
- **Smart `OrchestratorRouter`**: Automatically routes quick conversational questions directly for minimal latency while delegating explicit background requests (`"background mein karo"`) or multi-step coding/research tasks to background workers (`perla/orchestrator/router.py`).
- **Voice, Telegram, Brain & Dashboard Control**:
  - Manage workers hands-free or from Telegram: `"workers status"`, `"running tasks"`, `"cancel task 1"`, `"sab tasks cancel karo"`, `"task 1 ka result batao"`, and `/workers` — while keeping personal todo commands (`"my tasks"` / `"mere tasks batao"`) completely untouched.
  - Standalone Brain exposes built-in `delegate_task`, `list_worker_tasks`, and `cancel_worker_task` tools.
  - Monitor and stop workers live in the Dashboard **Live Workers** panel (`/api/workers*`, SSE `workers_active` badge, CSRF-locked **Cancel** and **Cancel All**).

### 20. Global Hold-to-Talk (`Hold ⌥Space`), Independent Speaker Mute & 4-Button HUD Bar

- **Global Keyboard Hold-to-Talk (`Hold ⌥Space`)**: Hold **`⌥Space`** anywhere on macOS to speak long, thoughtful prompts without interruption — Perla **ignores silence timeouts** while the key is held down and submits immediately on release. A quick tap (`<0.30s`) automatically hands off to normal auto-VAD listening.
- **Clean 4-Button Hover Bar (`ui/PerlaHUD.swift`)**: Hovering the Living Pearl Orb HUD reveals four instant controls (also mirrored in the macOS menu bar):
  1. **Mic Mute (`⌥⇧M`)** — Releases the hardware microphone cleanly (`0%` CPU, orange mic dot OFF).
  2. **Independent Speaker Mute** — Silences Perla's TTS playback and audio chimes while keeping your microphone listening and live HUD text captions active (ideal for silent/library/office sessions).
  3. **Stop (`⌥⇧S`)** — Cleanly cancels long >20s `agy`/`claude` PTY turns and stops playback **without** re-arming the mic.
  4. **Capture Screen** — Captures the active window with the visual screen bubble.

### 21. Universal Interactive Visual Tutor (V2 & V3)

Works on **any website or macOS application** — Google Chrome, VS Code, Colab, Screener, WhatsApp, AWS Console, Excel, PDFs, or native desktop apps — turning your live screen into a synchronized voice-and-pointer interactive classroom (`ui/PerlaPointer.swift`, `perla/ui/guided_tour.py`, `perla/ui/anchor_tracker.py`):

- **Dual-Window Native macOS Architecture (`ui/PerlaPointer.swift`)**:
  - **Click-Through Full-Screen Visual Canvas**: Draws smooth spotlight rings, dimmed backdrops, gliding pointers, and live annotations across apps without stealing focus or blocking your clicks.
  - **Non-Activating Frosted Glass Floating Pill**: Interactive teaching controls with **`💡 Explain` / `Aur Deep`** (2–3 layer progressive disclosure), instant **`Next →`**, **`← Back`**, **`⏸/▶ Pause`**, **`🎙 Ask`**, **`✕ Stop`**, **1-tap Micro-Quiz chips**, hover-paused auto-advance countdown, and global shortcuts (**`⌥→`**, **`⌥←`**, **`⌥E`**, **`⌥P`**, **`⌥Esc`**).
- **On-Screen Live Annotations V3**:
  - Animated glowing Bézier **`connector`** arrows linking cause-and-effect regions across the screen.
  - Numbered **`badge_pin`** markers (`1 → 2 → 3`) for step-by-step code, chart, or UI walkthroughs.
  - **`🟢 GREEN FLAG` / `🚩 RED FLAG`** stamps for rapid code, financial, or architecture callouts.
  - Frosted blur **`occlusion`** predict-reveal veils that mask an answer until you predict it or tap to reveal.
- **Hardware PortAudio Beat Sync**: Uses exact PortAudio `samples_emitted` playback markers (`perla/audio/playback.py`) to trigger mid-sentence pointer glides and annotation reveals in lockstep with spoken words.
- **Amber Doubt Mode & 16-Bar Voice Feynman Explain-Back**:
  - Holding **`⌥Space`** or interrupting by voice switches the pill into **Amber Doubt Mode**, auto-pausing the tour, preserving active step context (`~/.perla/active_tour_context.json`), and resuming smoothly after a 1-breath answer.
  - Built-in **16-bar live audio-level Voice Feynman Explain-Back** lets you explain a concept back in your own words to verify mastery.
- **Mentor FSRS-6 / Elo / CFI Checkpoints**: Integrates quiz and explain-back outcomes directly into the Senior SWE Mentor engine (`~/.perla/mentor.db`) updating FSRS-6 intervals, Hybrid Elo mastery, and Concept Fragility Index (CFI).
- **3-Tier Self-Healing Scroll & Tab Drift Anchors (`perla/ui/anchor_tracker.py`)**:
  - **Step 0 (Tab / App Switch Guard)**: Detects app or browser tab switches (~10 ms) and auto-pauses cleanly instead of drawing ghost pointers over the wrong window.
  - **Tier 1 (Browser DOM / Scroll Delta)**: Reads live Chrome/Safari `getBoundingClientRect()` + `scrollY` (JSON-escaped, injection-safe) and optionally scrolls off-screen targets into view.
  - **Tier 2 (`AXUIElement`)**: Resolves live macOS accessibility element positions and sizes across native desktop apps.
  - **Tier 3 (Apple Vision ROI OCR)**: Fuzzy-matches `anchor_text` via on-device Vision OCR to snap pointers back onto scrolled or reflowed text, with window-relative fallback.

### 22. 5-Layer Zero-Token Continuous Screen Watcher (`perla/vision/screen_watcher.py`)

Gives Perla continuous local screen awareness for study and debugging while cutting cloud vision token cost by **95–99%**:

| Layer | Cost | Mechanism |
|---|---|---|
| **Layer 0 — Privacy & Metadata Gate** | `0 tokens` (<2 ms) | Enforces `check_active_screen_privacy()` plus continuous-watcher exclusions (auto-pauses on messaging apps like WhatsApp/Messages/Telegram, password managers, banking, and incognito windows — never captures pixels or writes to disk). |
| **Layer 1 — Perceptual Thumbnail Diff** | `0 tokens` (<5 ms) | Computes a tiny `160×90` thumbnail perceptual diff (`dHash` + tile-MSE) and skips idle/cursor/clock frames (`<3%` pixel delta). |
| **Layer 2 — On-Device Apple Vision OCR** | `0 tokens` | Runs Apple Silicon `VNRecognizeTextRequest` + line-level text-delta extraction into a bounded in-memory ring buffer and optional `0o600` rolling JSONL timeline. |
| **Layer 3 — Local Heuristic Triggers** | `0 tokens` | Detects Python/Swift/HTTP/network tracebacks and Study Mode dwell/stuck intervals locally with cooldown deduplication. |
| **Layer 4 — Ultra-Low-Token Context** | **95–99% savings** | Sends concise **text-first** deltas (`≤1,200` chars, zero image tokens) for code/terminal/docs, attaching a padded **`≤640px` JPEG ROI crop** only when you ask about visual charts/diagrams/UI or OCR is sparse. |

---

## Voice Commands & Hotkeys Cheat Sheet

### Wake, Barge-In & Global Hotkeys

| Input / Say | Action |
|---|---|
| `"Hey Perla"` / `"Hey Perla, <request>"` | Wake Perla or speak a one-breath English/Hinglish command |
| *(Speak while Perla is talking)* | **Barge-in** — interrupts playback in ~2 ms and keeps your opening words |
| **`⌥Space`** *(macOS)* / **`Ctrl+Shift+Space`** *(Windows)* | **Hold-to-Talk / Push-to-Talk** — **Hold `⌥Space`** for uninterrupted long prompts (ignores silence timeouts until release); quick tap (`<0.30s`) hands off to normal auto-VAD |
| **`⌥D`** *(macOS)* / **`Alt+Shift+D`** *(Windows)* / `"Undo dictation"` | **Perla Flow Dictation** — dictate into any focused app with app-aware formatting & fail-closed password guard |
| **`⌥⇧M`** *(macOS)* / **`Ctrl+Shift+M`** *(Windows)* / `"Mute Perla"` | **Mic Mute** — releases hardware mic (`0%` CPU, macOS orange mic dot OFF) & stops TTS; unmute/PTT restarts capture + resets VAD/KWS |
| *(HUD Hover Bar / Menu Bar: Speaker icon)* | **Independent Speaker Mute** — silences Perla TTS + audio chimes while keeping microphone listening and live HUD captions active |
| **`⌥⇧S`** *(macOS)* | **Instant Stop** — stops TTS playback & cancels pending action without re-arming the mic |
| `"Go to sleep"` / `"So jao"` / `"Bas karo"` / `"Bye Perla"` | Exit follow-up loop and return to quiet standby *(customizable in `~/.perla/keywords.txt`)* |

### Universal Visual Tutor (V2 & V3) Global Shortcuts & Pill Controls

| Shortcut / Pill Control | Action |
|---|---|
| **`⌥→`** / **`Next →`** | Advance immediately to the next guided step |
| **`⌥←`** / **`← Back`** | Jump back to the previous guided step |
| **`⌥E`** / **`💡 Explain` / `Aur Deep`** | Expand 2–3 layer progressive disclosure depth on the current step |
| **`⌥P`** / **`⏸/▶ Pause`** | Pause or resume narration & hover-paused auto-advance countdown |
| **`Hold ⌥Space`** / **`🎙 Ask`** | Enter **Amber Doubt Mode** (auto-pause tour, ask a doubt, 1-breath voice resume) |
| **`⌥Esc`** / **`✕ Stop`** | End the active visual tour cleanly |

### Memory, Modes & Personal Assistant

| Say (English or Hinglish) | Action |
|---|---|
| `"Yaad rakhna ..."` / `"Remember that ..."` | Save a long-term fact to Hybrid Semantic Memory (`~/.perla/memory/`) |
| `"Mere baare mein kya yaad hai"` / `"What do you remember about ..."` | Recall stored facts (BM25 + Hinglish↔English RRF semantic search) |
| `"Bhool jao ..."` / `"Forget that"` | Remove a stored memory fact |
| `"Brief mode on"` / `"Study mode on"` / `"Focus mode on"` / `"Normal mode"` | Switch response style live (overrides `auto_persona`) |
| `"Note save karo ..."` / `"Read my notes"` | Append or read Markdown voice notes (`~/.perla/notes.md`) |
| `"10 minute baad yaad dilana ..."` / `"Kal subah 8 baje alarm lagao"` / `"Timers check karo"` | Restart-safe timers & alarms (`~/.perla/tasks_state.json`) |
| `"Todo add karo ..."` / `"Mere tasks batao"` / `"Todo done 1"` | Persistent todo list (`~/.perla/tasks_state.json`) |

### Everyday OS Controls, Media & Voice Routines (~1 ms)

| Say (English or Hinglish) | Action |
|---|---|
| `"Open Chrome"` / `"Next tab"` / `"Scroll down"` / `"Zoom in"` / `"Again"` | Instant local browser & app actions |
| `"Kitne baje hain"` / `"Aaj kya date hai"` / `"Battery kitni bachi hai"` | Instant local time, date, and battery report |
| `"Weather batao"` / `"Weather in Mumbai"` / `"Bengaluru ka weather"` | Zero-key Open-Meteo live weather |
| `"Mera resume dhundo"` / `"Find file budget open"` | Spotlight (`mdfind`) / Windows local file search |
| `"Play music"` / `"Pause music"` / `"Next song"` / `"Kaunsa gaana chal raha hai"` | Spotify / Apple Music / system media controls |
| `"Dark mode on"` / `"Brightness up"` / `"DND on"` / `"Volume up"` / `"Window left half"` | System toggles, volume & window tiling |
| `"Lock screen"` / `"Dry run on"` / `"Dry run off"` | SafetyGate-protected actions (`"confirm"` required) & preview mode |
| `"Study time"` / `"Work start"` / `"Break time"` / `"Routines batao"` | Multi-step voice routines (`~/.perla/routines.yaml`) |

### Vision, Documents, Web, YouTube & Writing

| Say (English or Hinglish) | Action |
|---|---|
| `"Screen dekho"` / `"Is error ko samjhao"` / `"What is on my screen"` | Privacy-guarded active-window multimodal vision |
| `"Is pdf ko summarize karo"` / `"Is slide ko samjhao"` / `"Is sheet ka total batao"` | Local PDF/PPTX/XLSX/CSV/doc reader + numeric stats |
| `"Isko explain karo"` / `"Clipboard padho"` / `"Is tab mein kya hai"` | Fast active app, browser URL & selected-text context (~30 ms) |
| `"Is video ko summarize karo"` / `"Summarize this video"` / `"Is video ke key points"` | YouTube caption summary (`watch`, `youtu.be`, `shorts`) |
| `"Is page ko summarize karo"` / `"Summarize this article"` / `"Read this page"` | Clean webpage article summary (privacy blocklist enforced) |
| `"Isko polite banao"` / `"Rewrite this formally"` / `"Grammar fix karo"` | Draft-first copy-ready rewrite (never auto-sends) |

### Calendar, Proactive Companion, Meetings & Diagnostics

| Say (English or Hinglish) | Action |
|---|---|
| `"Aaj ki meetings batao"` / `"Google calendar check karo"` / `"What's on my schedule"` | Zero-OAuth Google Calendar `.ics` upcoming events |
| `"Morning briefing"` / `"Aaj ka plan batao"` / `"Today's briefing"` | On-demand daily briefing (weather + todos + calendar) |
| `"Shaam ko yaad dilana ..."` / `"Follow up later ..."` | Persistent proactive follow-up reminder |
| `"Meeting record karo"` / `"Start meeting recording"` | Consent-first local meeting audio recording |
| `"Meeting stop karo"` / `"Summarize this meeting"` | Stop recording & save Markdown transcript + decisions + action items |
| `"Action items add karo"` / `"Add meeting action items"` | Sync extracted meeting action items into persistent todos |
| `"Diagnostics chalao"` / `"Audio check karo"` / `"Run diagnostics"` | Spoken in-process `perla-doctor` self-diagnostics |

### Second Brain RAG, Control Center Dashboard, Mentor, Focus Guardian & Voiceprint

| Say (English or Hinglish) | Action |
|---|---|
| `"Mere notes mein ..."` / `"Search my notes for ..."` / `"Second brain search ..."` | Hybrid FTS5 + bilingual RRF search over indexed local folders with file citations |
| `"Second brain index karo"` / `"Reindex my notes"` / `"Sync my notes"` | Run background incremental Second Brain re-index |
| `"Dashboard kholo"` / `"Open dashboard"` / `"Open control center"` | Open the localhost-only Pearl Control Center (`http://127.0.0.1:7788`) |
| `"Voiceprint status"` / `"Main kaun hoon"` / `"Who am i"` | Report multi-user Voiceprint Lock enrollment or identify the last verified speaker |
| `"Focus score"` / `"Aaj ka focus"` / `"Mera focus score"` | Spoken daily focus score, focused vs distracted time, top distraction & nudge count |
| `"Code roast karo"` / `"Roast my code"` *(Telegram: `/roast <code>`)* | Privacy-guarded 5-YoE Senior SWE Code Review Roast of clipboard/pasted code |
| `"Drill mode on"` / `"Weak points batao"` *(Telegram: `/quiz`, `/radar`)* | FSRS-6 Senior SWE active-recall drill, weakness radar & Telegram micro-quizzes |

### Multi-Session Watcher & Prompt Router (`agy` & `claude`, Voice + Telegram)

| Say / Telegram Message (English or Hinglish) | Action |
|---|---|
| `"Sessions batao"` / `"List sessions"` / `"Active sessions"` | List recent `agy` & `claude` sessions numbered newest-first |
| `"Watch session 2"` / `"Session 2 ko watch karo"` | Watch session #2 from EOF, summarize last status, and push new replies to Telegram & HUD |
| `"Session status"` / `"Session 2 ka last status batao"` / `"Summarize session 2"` | Bounded tail summary of the watched or specified session (secrets redacted) |
| `"Unwatch session"` / `"Stop watching session"` / `"Session watch band karo"` | Stop watching the active session cleanly |
| `"Session 2 ko bolo ..."` / `"Watched session ko bolo ..."` / `"Ask session 2 ..."` | Route prompt to live `agy` PTY, headless `agy --conversation`, or `claude --resume` (`Remote SafetyGate` enforced on Telegram) |
| `/study` / `/study pin <ref>` / `/study <prompt>` *(Telegram)* | Inspect, pin, or message your dedicated Study session (e.g., interview prep) without cluttering your main session context |
| `/cat list` / `/cat pin <category> <ref>` / `/cat <category> <prompt>` *(Telegram)* | List, pin, or route prompts to any category-pinned session (e.g., `work`, `study`, `research`) |
| `/sessions` / `/sessions pinned` *(Telegram)* | List recent or category-pinned sessions with ready-to-run native resume commands (`agy --resume <id>` / `claude --resume <id>`) |

### Perla Voice-First Orchestrator (Background Workers, Voice + Telegram)

| Say / Telegram Message (English or Hinglish) | Action |
|---|---|
| `"Background mein karo ..."` / *(multi-step coding or research task)* | Delegate task to non-blocking `WorkerPool` (up to 4 concurrent workers, per-repo write locks) while voice chat stays free |
| `"Workers status"` / `"Running tasks"` / `/workers` | Report active & recently completed background workers *(personal todos `"my tasks"` remain untouched)* |
| `"Task 1 ka result batao"` | Read back the summary/output of completed worker task #1 |
| `"Cancel task 1"` / `"Sab tasks cancel karo"` | Process-tree cancel a specific worker or all active background workers (also available via CSRF-locked Dashboard **Live Workers**) |

---

## Privacy, Security & Async Diagnostic Logs

### Built-In Privacy & Safety Guardrails

- **Secrets Stay Out of `config.yaml`**: API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `NVIDIA_API_KEY`, `OPENAI_API_KEY`), `GOOGLE_CALENDAR_ICS_URL`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_ALLOWED_CHAT_ID` are read strictly from environment variables or `~/.perla/secrets.env` (`chmod 600`).
- **True Hardware Mic Release on Mute**: Muting stops `AudioCapture` completely (`0%` capture CPU, macOS orange mic indicator dot OFF) rather than merely discarding audio frames; unmuting or Push-to-Talk cleanly restarts capture and resets VAD/KWS.
- **Localhost-Only Control Center**: `perla-dashboard` strictly binds to `127.0.0.1` (never `0.0.0.0`), validates `Host`/`Origin`, requires a per-process `X-Perla-CSRF` token on mutations, rejects meeting path traversal, refuses secrets in memory writes, and keeps `secrets.env` strictly write-only over HTTP.
- **Second Brain Symlink Containment & Secret Exclusion**: Enforces symlink root-containment inside indexed folders and strictly skips `.env`, `secrets.env`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `.netrc`, and private keys.
- **100% Local Owner Voiceprint**: Stored locally in `~/.perla/voiceprint.npy` (`0600`) with zero cloud audio uploads.
- **Pre-Capture Guards**: Vision Privacy Guard blocks password managers, incognito/private windows, and banking/OTP/login screens *before* capturing pixels; Document Reader refuses `.env`/`secrets.env`/`.pem`/`.key` files; Webpage Reader blocks auth/banking/checkout/`localhost` domains; Personal Memory refuses passwords/OTPs/API keys/PINs.
- **Action & Remote Locks**: Desktop `SafetyGate` requires confirmation for risky actions; MCP write-locks gate mutating tools; Telegram Bridge enforces a single-user `chat_id` whitelist + Remote `SafetyGate`; Meeting Copilot never auto-records without explicit consent.

### Async Write-Only Diagnostic Logs & Auto-Cleanup (`~/.perla/logs/`)

Perla writes **100% non-blocking, async, write-only diagnostic logs** purely for troubleshooting — **never** read back into LLM prompts, memory, or runtime decisions:

- **`~/.perla/logs/perla.log`** — Bounded `QueueHandler` (`put_nowait`, drops if full) -> background `QueueListener` -> `RotatingFileHandler` with automatic secret/API-key/token/ICS-URL redaction.
- **`~/.perla/logs/events.jsonl`** — Bounded async background queue emitting redacted structured JSONL diagnostic events without ever blocking voice/STT/LLM/TTS.
- **`LogMaintainer` Background Daemon** — Runs at startup and every `cleanup_interval_minutes` (default `60` min) to delete logs and stale temp captures (`perla_screen_*`, `perla_tts_*`) older than `retention_days` (default `7` days), enforce `max_total_mb` (default `25` MB), and atomically trim `events.jsonl` and `~/.cache/perla/latency.jsonl`.

```yaml
logging:
  enabled: true
  dir: "~/.perla/logs"
  level: "INFO"
  retention_days: 7
  max_file_mb: 5
  backup_count: 3
  max_total_mb: 25
  cleanup_interval_minutes: 60
```

```bash
# Quick log & health inspection
tail -n 40 ~/.perla/logs/perla.log
tail -n 20 ~/.perla/logs/events.jsonl
perla-doctor
```

---

## Architecture & Project Structure

```text
                       [MacBook / Windows / Bluetooth Mic]
                                        │
                                        ▼
        ┌────────────────────────────────────────────────────────────────┐
        │ AudioCapture (48kHz native, blocksize=0) / Hardware AEC (mac) │
        │  -> Mute Mic Release + 5s Stall Watchdog -> 16kHz chunks      │
        │  -> RMS + Silero VAD / sherpa-onnx KWS / Owner Voiceprint     │
        └───────────────────────────────┬────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
       [While Speaking: Barge-In]               [Wake / Follow-Up Speech]
       Interrupts playback (~2ms)              macOS 26 SpeechAnalyzer (live)
       & preserves pre-roll audio              + MLX / Faster-Whisper
                                               + Acoustic Semantic Smart Turn
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        ▼
        ┌────────────────────────────────────────────────────────────────┐
        │  Instant Local Router (~1ms) · Memory · Second Brain RAG       │
        │  Routines · Alarms · Privacy Guards (Vision/Docs/Web/Safety)   │
        └───────────────────┬───────────────────────┬────────────────────┘
                            ▼                       ▼
        ┌─────────────────────────────────┐  ┌──────────────────────────┐
        │   Standalone Streaming Brain    │  │  Live Interactive PTY    │
        │  Groq/Gemini/NVIDIA/Ollama SSE  │  │  `agy` / `claude` TUI    │
        │  + Local/RAG/MCP Tools          │  │  + Transcript Watcher    │
        │  + ClauseSplitter + Backchannel │  └────────────┬─────────────┘
        └───────────────┬─────────────────┘               │
                        └────────────────┬────────────────┘
                                         ▼
        ┌────────────────────────────────────────────────────────────────┐
        │ Zero-Disk Streaming Edge TTS (or Qwen3 MLX / Kokoro / say)     │
        │  -> sounddevice / afplay + Floating Living Pearl Orb HUD       │
        └────────────────────────────────────────────────────────────────┘

  Background Daemons: Hot Config Reload · Local Control Center (127.0.0.1:7788)
                      Second Brain Folder Watcher · Proactive Companion (Call/DND Gates)
                      Consent-First Meeting Copilot · Zero-Port Telegram Bridge
                      Async Write-Only Logs + LogMaintainer Auto-Cleanup
```

### Project Structure

```text
perla-live/
├── config.yaml                       # Live hot-reloaded configuration
├── pyproject.toml                    # Package metadata & 6 CLI scripts (perla, perla-live, perla-setup, perla-doctor, perla-bridge, perla-dashboard)
├── scripts/
│   └── verify.sh                     # Fast regression guard (pytest + Swift UI smoke + ruff)
├── ui/
│   ├── PerlaHUD.swift / perla-hud    # Native macOS Living Pearl Orb + Caption Bubble + Hold-to-Talk + Independent Speaker Mute
│   ├── PerlaPointer.swift / perla-pointer # Dual-window Universal Visual Tutor V2/V3 (click-through canvas + frosted glass pill + Live Annotations)
│   ├── PerlaAEC.swift / perla-aec    # Native VoiceProcessingIO hardware AEC helper
│   ├── PerlaSTT.swift / perla-stt    # Native macOS 26 SpeechAnalyzer streaming STT helper
│   └── PerlaMeetingAudio.swift / perla-meeting-audio  # Consent-first ScreenCaptureKit meeting audio helper
├── perla/
│   ├── cli.py                        # CLI entrypoint wrapper forwarding to perla.live_pty.main
│   ├── live_pty.py                   # Interactive PTY + Headless + Standalone Brain orchestrator + Mute/Stall recovery
│   ├── config.py                     # Dataclass YAML + environment variable config loader
│   ├── doctor.py                     # `perla-doctor` 19-check diagnostics, --enroll-voice, --index-folder, --setup-mcp, autostart
│   ├── audio/
│   │   ├── capture.py                # Native-rate capture + resampling + prefer_builtin_mic + stall detection + restart
│   │   ├── barge_in.py               # Adaptive speaker & headphone voice barge-in detector
│   │   ├── playback.py               # Interruptible playback (afplay / sounddevice zero-disk stream)
│   │   ├── sherpa_kws.py             # Zero-training `sherpa-onnx` custom KWS (`~/.perla/keywords.txt` wake/sleep/stop)
│   │   ├── vad.py                    # Local Silero ONNX VAD speech gate
│   │   ├── voiceprint.py             # Local Owner Voiceprint Lock (3D-Speaker CAM++ ONNX + DSP MFCC/pitch fallback)
│   │   ├── wake_word.py              # Unified streaming KWS router (sherpa-onnx -> openWakeWord -> Silero/Whisper)
│   │   └── cues.py                   # Audio chime cues (ding, send, error)
│   ├── stt/
│   │   ├── apple_speech.py           # macOS 26 SpeechAnalyzer streaming STT + smart hybrid routing
│   │   ├── endpointing.py            # Partial-aware adaptive end-of-turn silence timeout + linguistic cues
│   │   ├── smart_turn.py             # Acoustic semantic Smart Turn (`pipecat-ai/smart-turn` INT8 ONNX + prosody fallback)
│   │   ├── whisper_mlx.py            # Apple Silicon MLX Whisper + dual-model cache + idle unload
│   │   └── faster_whisper_engine.py  # Windows/Linux Faster-Whisper + Hinglish filter + idle unload
│   ├── tts/
│   │   ├── edge_tts_engine.py        # Free Microsoft Edge Neural TTS (dynamic prosody + gapless DSP + zero-disk stream)
│   │   ├── backchannels.py           # 12 intent-bucketed loudness-normalized backchannels (also active on live PTY turns)
│   │   ├── chatterbox_tts.py         # 100% free offline Chatterbox Multilingual MLX (10s voice_ref.wav clone + idle unload)
│   │   ├── qwen3_tts.py              # Offline MLX Qwen3-TTS (Perla Voice v4: 8-bit/4-bit streaming, Dual-Script bridge, 28 homographs, entity normalizer, anti-loop cap & idle-window prefetch)
│   │   ├── kokoro_tts.py             # Offline Kokoro ONNX TTS (incl. Multi-Lang Hindi `hf_alpha`/`hf_beta`)
│   │   ├── sarvam_tts.py             # Optional Sarvam AI Bulbul TTS (`SARVAM_API_KEY`, silent failover to Edge-TTS)
│   │   ├── sherpa_tts.py             # Offline sherpa-onnx TTS wrapper & Kokoro Multi-Lang Hindi integration
│   │   ├── macos_fallback.py         # Built-in macOS `say` fallback
│   │   └── text_cleaner.py           # Markdown/code stripper, 40 Roman-Hindi pronunciation fixes & sentence splitter
│   ├── orchestrator/
│   │   ├── models.py                 # WorkerTask state, status enums & bounded result models
│   │   ├── pool.py                   # Non-blocking WorkerPool (max 4 workers, per-repo write-locks, process-tree cancel)
│   │   ├── router.py                 # Smart OrchestratorRouter (direct chat vs background worker delegation)
│   │   ├── commands.py               # Voice & Telegram worker command parser (`workers status`, `cancel task`, `/workers`)
│   │   └── notifier.py               # Non-intrusive worker completion/failure HUD, TTS & Telegram notifier
│   ├── brain/
│   │   ├── providers.py              # Groq/Gemini/NVIDIA/Ollama/OpenAI-compat registry + secrets.env loader
│   │   ├── streaming_client.py       # Pure-stdlib OpenAI-compatible SSE client with barge-in cancel
│   │   ├── clause_splitter.py        # Incremental token-to-clause splitter for minimum TTFA
│   │   ├── tools.py                  # Safe local tool registry (`search_second_brain`, memory, tasks) + MCP integration
│   │   ├── session.py                # Sliding-window sessions (~/.perla/sessions/) + USER.md/persona builder
│   │   └── engine.py                 # StandaloneBrain with auto-failover cascade & tool-calling loop
│   ├── vision/
│   │   ├── privacy.py                # Strict pre-capture Vision Privacy Guard
│   │   ├── capture.py                # Active-window capture + max-1280px JPEG q82 resize + cleanup
│   │   ├── screen_watcher.py         # 5-Layer Zero-Token Continuous Screen Watcher (privacy gate, 160x90 diff, Apple Vision OCR, local triggers, 640px ROI)
│   │   ├── vision_client.py          # Multimodal Vision cascade (Gemini/NVIDIA/Groq/Ollama/openai-compat)
│   │   └── documents.py              # Zero-heavy-dep PDF/PPTX/XLSX/CSV/TSV/Text reader + active doc finder
│   ├── memory/
│   │   ├── store.py                  # Persistent Personal Memory (USER.md, MEMORY.md, daily logs, SQLite FTS5)
│   │   └── semantic.py               # Hinglish-English bilingual concept/trigram vectors + RRF fusion
│   ├── rag/
│   │   ├── indexer.py                # Local Second-Brain Folder RAG (SQLite WAL + FTS5 + bilingual RRF + symlink guard)
│   │   └── watcher.py                # Incremental folder watcher (`watchfiles` or zero-dep mtime polling)
│   ├── web/
│   │   ├── dashboard.py              # Localhost-only Control Center server (`127.0.0.1:7788`, CSRF/Origin, write-only secrets)
│   │   └── ui_html.py                # Offline dark/light Pearl Control Center single-page HTML/CSS/JS UI
│   ├── actions/
│   │   ├── commands.py               # Instant ~1 ms OS controls, weather, file finder, media, window tiling
│   │   ├── calendar_sync.py          # Zero-OAuth Google Calendar .ics parser & upcoming event sync
│   │   ├── routines.py               # Composable voice routines + optional ~/.perla/routines.yaml
│   │   ├── shell_hook.py             # Opt-in zsh/bash/PowerShell build-hook copilot & secret scrubber
│   │   ├── diagnostics.py            # Voice-driven self-diagnostics ("diagnostics chalao")
│   │   └── safety.py                 # SafetyGate (confirmation for risky actions + dry-run mode)
│   ├── dictation/
│   │   ├── engine.py                 # Perla Flow Dictation controller & undo
│   │   ├── formatter.py              # App-aware formatting & personal dictionary
│   │   └── injector.py               # Fail-closed secure-field guard & atomic clipboard injection
│   ├── mentor/
│   │   ├── fsrs.py / curriculum.py   # Pure-Python FSRS-6 scheduler & 8-pillar 44-concept 5-YoE Skill DAG
│   │   ├── store.py / engine.py      # SQLite WAL+FTS5 mentor DB, Hybrid Elo & root-gap detection
│   │   ├── telegram_quiz.py          # 60s inline-button Telegram micro-quizzes & /radar
│   │   ├── code_roast.py             # Privacy-guarded 5-YoE Code Review Roast engine
│   │   └── vault_sync.py / friction_watcher.py  # Obsidian vault sync & terminal friction bridge
│   ├── mcp/
│   │   ├── client.py                 # Pure-stdlib JSON-RPC 2.0 MCP stdio client & lazy MCPManager
│   │   ├── presets.py                # Google & Mac opt-in MCP presets (`perla-doctor --setup-mcp`)
│   │   └── safety.py                 # Read vs mutating MCP tool write-lock classifier
│   ├── proactive/
│   │   ├── automations.py            # Personal natural-language daily/weekly automations (~/.perla/automations.json)
│   │   ├── event_triggers.py         # Build-fail, long-cmd, low-battery & EOD uncommitted-git triggers
│   │   ├── focus_guardian.py         # Opt-in distraction nudge & daily focus score tracker
│   │   ├── gates.py                  # Call/DND/Focus/mute silence gates (`speak` / `silent_pill` / `suppress`)
│   │   └── scheduler.py              # Morning Briefing, 5-min nudges, 90-min Break Coach, Follow-Ups & Automations
│   ├── meetings/
│   │   └── copilot.py                # Consent-first Meeting Copilot, Markdown transcripts & todo sync
│   ├── bridge/
│   │   ├── hitl_bridge.py            # Single-use nonce HITL RemoteApprovalBroker & inline callbacks
│   │   └── telegram.py               # Zero-port Telegram text/voice/photo/doc Vision, live agy/claude routing & Remote SafetyGate
│   ├── gateway/
│   │   ├── claude_watcher.py         # Scoped native Claude Code JSONL watcher (~/.claude/projects/**/*.jsonl)
│   │   ├── session_watcher.py        # Multi-session agy/claude watcher & follow-up prompt router
│   │   └── multi_cli.py              # Minimal AppleScript execution helper
│   ├── wake/
│   │   └── phrase_detector.py        # Custom wake phrase + phonetic alias matcher
│   ├── ui/
│   │   ├── hud.py                    # Two-way IPC bridge to Perla HUD (macOS Swift / Windows Tkinter)
│   │   ├── pointer.py                # IPC controller for PerlaPointer visual spotlight & live annotations overlay
│   │   ├── guided_tour.py            # Universal Visual Tutor V2/V3 engine (progressive disclosure, micro-quizzes, beat sync, Doubt Mode, Feynman)
│   │   ├── anchor_tracker.py         # 3-Tier Self-Healing Scroll & Tab Drift Anchors (Chrome DOM/scroll + AXUIElement + Apple Vision OCR)
│   │   └── windows_hud.py            # Low-CPU pure-stdlib Tkinter HUD + Win32 hotkeys + pystray tray
│   └── utils/
│       ├── autostart.py              # Opt-in macOS LaunchAgent & Windows Startup headless launcher helpers
│       ├── context.py                # Active-app, browser tab/Windows UIA URL, YouTube/webpage & rewrite
│       ├── logging_manager.py        # Async non-blocking write-only logs (~/.perla/logs/) + LogMaintainer
│       ├── modes.py                  # Normal / Brief / Study / Focus voice modes + Auto App-Aware Persona
│       ├── notes_timers.py           # Markdown notes, restart-safe alarms/timers & persistent todos
│       ├── latency.py                # Per-turn JSONL latency profiler (~/.cache/perla/latency.jsonl)
│       ├── screen.py                 # Screen awareness trigger detection & silent capture
│       ├── stdio_guard.py            # Thread-safe MLX/library stdout/stderr suppressor keeping PTY/TUIs clean
│       └── subprocess_utils.py       # Cross-platform subprocess pipe cleanup, zombie reaping & Windows no-window helpers
├── assets/                           # Synthesized cue WAV sounds (ding, send, error)
└── tests/                            # 1,680+ unit/UI/contract/Windows-parity/Swift-UI + 3 live E2E pytest suites
```

---

## Configuration (`config.yaml` & `~/.perla/secrets.env`)

All runtime settings live in [`config.yaml`](config.yaml) and **hot-reload automatically** while `perla-live` is running (TTS voice/speed, wake phrase, voiceprint toggle/threshold, VAD, barge-in, Whisper prompt, and Dashboard RAG folders).

### User Data & State Files (`~/.perla/`)

| Path | Purpose |
|---|---|
| `~/.perla/secrets.env` | Private API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `NVIDIA_API_KEY`, `SARVAM_API_KEY`), `GOOGLE_CALENDAR_ICS_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_CHAT_ID`, plus optional local overrides (`PERLA_TTS_ENGINE`, `PERLA_QWEN3_*`, `PERLA_STT_*`, `PERLA_VOICEPRINT_*`) (`chmod 600`, write-only via Dashboard) |
| `~/.perla/models/` | Local neural voice pack (`perla-doctor --setup-models`) and optional local Apple Silicon MLX Hinglish Voice (`Perla Voice v4` 8-bit/4-bit) & Ears (`Perla Ears v1`) models |
| `~/.perla/active_tour_context.json` | Live Universal Visual Tutor step state enabling `Hold ⌥Space` Amber Doubt Mode context handoff |
| `~/.perla/voice_ref.wav` | Optional 10-second reference clip for offline Chatterbox Multilingual MLX voice cloning |
| `~/.perla/keywords.txt` | Plain-text zero-training `sherpa-onnx` KWS keywords (`wake` / `sleep` / `stop`) |
| `~/.perla/voiceprints/` | Multi-user local Voiceprint Lock profiles (`<name>.npy`, `<name>_anchor.npy`, `.json`, `chmod 600`) |
| `~/.perla/mentor.db` | Senior SWE Mentor FSRS-6 spaced repetition, mastery Elo & weak-point SQLite WAL database (`chmod 600`) |
| `~/.perla/focus_stats.json` | Opt-in Focus Guardian daily focused vs distracted stats & focus score (`chmod 600`) |
| `~/.perla/vault/` | Voice capture daily PKM notes (`daily/`) and synced Senior SWE Mentor Obsidian notes (`mentor/`) |
| `~/.perla/second_brain.db` | Local Second-Brain Folder RAG SQLite WAL + FTS5 + bilingual RRF index (`perla-doctor --index-folder`) |
| `~/.perla/memory/` | `USER.md`, `MEMORY.md`, `daily/YYYY-MM-DD.md`, and `memory.db` (FTS5 + bilingual semantic vectors) |
| `~/.perla/tasks_state.json` | Restart-safe alarms/timers and persistent todos |
| `~/.perla/notes.md` | Hands-free Markdown voice notes |
| `~/.perla/routines.yaml` | Optional custom multi-step voice routines |
| `~/.perla/mcp_servers.json` | Opt-in MCP tool server definitions (`perla-doctor --setup-mcp`) |
| `~/.perla/sessions/` | Standalone Brain sliding-window conversation sessions |
| `~/.perla/proactive_state.json` | Proactive companion dedup state & persistent follow-ups |
| `~/.perla/automations.json` | Personal daily/weekly recurring automations (`chmod 600`, voice/Telegram/Dashboard) |
| `~/.perla/meetings/` | Consent-first Markdown meeting transcripts, decisions & action items |
| `~/.perla/logs/` | Async write-only `perla.log` & `events.jsonl` (auto-cleaned after 7 days / 25 MB) |
| `~/.cache/perla/latency.jsonl` | Per-turn millisecond latency metrics (`perla-doctor`) |

### Environment Variable Overrides

| Variable | Overrides / Purpose |
|---|---|
| `PERLA_BACKEND` | `gateway.active_backend` |
| `PERLA_BRAIN_PROVIDER` | `brain.provider` (`auto` / `groq` / `gemini` / `nvidia` / `ollama` / `openai-compat`) |
| `PERLA_BRAIN_MODEL` | `brain.model` |
| `PERLA_STT_ENGINE` | `stt.engine` (`hybrid` / `apple` / `whisper`) |
| `PERLA_STT_MODEL` | `stt.model` (supports Hugging Face repo IDs and local paths with automatic `~/` expansion, e.g., `~/.perla/models/perla-whisper-large-v3-turbo-hinglish-4bit`) |
| `PERLA_TTS_ENGINE` | `tts.engine` (`edge` / `chatterbox` / `qwen3` / `kokoro` / `sarvam` / `macos`) |
| `PERLA_TTS_VOICE` | `tts.edge_voice` / `tts.voice` |
| `PERLA_QWEN3_MODEL` | `tts.qwen3_model` (supports Hugging Face repo IDs and local paths with automatic `~/` expansion, e.g., `~/.perla/models/perla-qwen3-tts-0.6b-hinglish-4bit`) |
| `PERLA_QWEN3_VOICE` | `tts.qwen3_voice` (e.g., `perla`) |
| `PERLA_QWEN3_DUAL_SCRIPT_HINGLISH` | `tts.qwen3_dual_script_hinglish` (`true` / `false` — invisible Roman-to-Dual-Script Hinglish bridge for Qwen3-TTS) |
| `PERLA_QWEN3_STREAMING_INTERVAL` | `tts.qwen3_streaming_interval` (progressive chunk streaming interval in seconds, default `0.5`) |
| `PERLA_WAKE_PHRASE` | `wake.phrase` |
| `PERLA_VOICEPRINT_ENABLED` | `wake.voiceprint_enabled` (`true` / `false` — enable local Voiceprint Lock without modifying `config.yaml`; also seeded from `~/.perla/secrets.env`) |
| `PERLA_VOICEPRINT_THRESHOLD` | `wake.voiceprint_threshold` (cosine similarity threshold clamped to `0.0`–`1.0`, default `0.72`; also seeded from `~/.perla/secrets.env`) |
| `PERLA_LOG_LEVEL` | `logging.level` |
| `PERLA_LOG_DIR` | `logging.dir` |
| `OLLAMA_BASE_URL` / `PERLA_OLLAMA_MODEL` / `PERLA_OLLAMA_VISION_MODEL` | Optional local Ollama host, chat model, and vision model overrides |

---

## Testing & Verification

Perla includes a comprehensive **1,680+ unit/UI + 3 live E2E** regression suite (covering V2–V4 waves, Voice Upgrade Waves 1–3, Perla Voice v4 Cute Swara Edition 8-bit/4-bit Qwen3-TTS, 28 Hinglish homograph disambiguators & anti-loop caps, `stdio_guard.py`, Hold-to-Talk & Independent Speaker Mute, Universal Visual Tutor V2 & V3, Live Annotations, PortAudio Beat Sync, Self-Healing Scroll/Tab Anchors, 5-Layer Zero-Token Screen Watcher, Category-Pinned Telegram Sessions `/study`/`/cat`/`/sessions`, Perla Voice-First Orchestrator Phases 1 & 2, Senior SWE Mentor Phases 1–3, multi-user voiceprint, Focus Guardian, mute/unmute recovery, cross-platform Windows parity, CI/CD contracts & compiled Swift UI smoke tests), **`19/19` `perla-doctor`** readiness checks, and `ruff` linting:

```bash
# Fast full regression guard (1,680+ unit/UI tests + config contracts + compiled Swift HUD smoke + ruff lint)
./scripts/verify.sh

# UI contracts & compiled Swift HUD binary smoke tests only
./scripts/verify.sh --ui

# Full suite PLUS real spoken-audio MLX Whisper wake E2E (+2 live tests)
./scripts/verify.sh --live
# or directly with pytest:
.venv/bin/pytest -m live

# Run all unit/UI tests verbosely / lint manually
.venv/bin/pytest -v
.venv/bin/ruff check --ignore E501 perla tests

# Check all 19/19 OS permissions, audio, KWS/Voiceprint, Smart Turn, RAG, subsystems & latency summary
perla-doctor
```

### CI/CD

GitHub Actions automates cross-platform validation and tag-based releases:

- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml)** — Runs on **merged PRs to `main`** (plus manual `workflow_dispatch`):
  - **Lint & Test Matrix** (`ubuntu-latest`, `windows-latest`, `macos-15`, Python 3.12): `ruff check --ignore E501 perla tests` + `pytest -q -m "not live"`.
  - **macOS Swift Helpers** (`macos-15`): compiles `ui/PerlaHUD.swift`, `ui/PerlaPointer.swift`, `ui/PerlaAEC.swift`, and `ui/PerlaMeetingAudio.swift` with `swiftc` (and conditionally compiles `ui/PerlaSTT.swift` when a macOS 26+ `SpeechAnalyzer` SDK is available).
  - **Package Build** (`ubuntu-latest`): validates wheel/sdist packaging via `python -m build` and `twine check dist/*`.
- **[`.github/workflows/release.yml`](.github/workflows/release.yml)** — Runs on version tags (`v*`) after passing the lint & test quality gate, builds `.whl` + `.tar.gz` artifacts + `SHA256SUMS.txt`, and publishes a GitHub Release with auto-generated release notes:

```bash
git tag v1.0.0 && git push origin v1.0.0
```

---

## License

MIT License — Copyright (c) 2026 Rewati Raman Prasad. See [LICENSE](LICENSE).
