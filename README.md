# Perla

[![CI](https://github.com/rewatiramanprasad/perla-live/actions/workflows/ci.yml/badge.svg)](https://github.com/rewatiramanprasad/perla-live/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Platform: macOS & Windows](https://img.shields.io/badge/Platform-macOS%20%26%20Windows-informational.svg)](#quick-start)

A lightweight, hands-free, Gemini-Live style personal voice assistant for **macOS (Apple Silicon)** and **Windows 10/11** — built for natural **English & Hinglish** voice interaction, ultra-low idle CPU (~0.3%–1%), and 100% local-first privacy.

Run Perla with its built-in **Standalone Streaming Brain** (free tiers on Groq, Google Gemini AI Studio, NVIDIA NIM, or 100% offline Ollama), wrap a live interactive terminal TUI (**Antigravity CLI `agy`**, **Claude Code `claude`**, or any custom CLI), or use **Zero-LLM Local-Only Mode** with zero subscriptions and zero API keys.

---

## Table of Contents

- [Highlights](#highlights)
- [Quick Start](#quick-start)
- [Using Perla Without Any Paid Subscription (macOS & Windows)](#using-perla-without-any-paid-subscription-macos--windows)
- [CLI Modes & Flags](#cli-modes--flags)
- [Feature Guide](#feature-guide)
- [Voice Commands & Hotkeys Cheat Sheet](#voice-commands--hotkeys-cheat-sheet)
- [Privacy, Security & Async Diagnostic Logs](#privacy-security--async-diagnostic-logs)
- [Architecture & Project Structure](#architecture--project-structure)
- [Configuration (`config.yaml` & `~/.perla/secrets.env`)](#configuration-configyaml--perlasecretsenv)
- [Testing & Verification](#testing--verification)
- [License](#license)

---

## Highlights

- **Cross-Platform Native Performance (macOS Apple Silicon + Windows 10/11)** — ~0.3%–1% idle CPU and ~135 MB resident RAM on Apple Silicon (`mlx-whisper` + compiled Swift helpers). On Windows 10/11, Perla automatically uses **Faster-Whisper** (CUDA `float16` or CPU `int8`), **Windows ConPTY (`pywinpty`)**, **Windows UIA** active browser URL extraction, zero-dependency Win32 global hotkeys (`Ctrl+Shift+Space` / `Ctrl+Shift+M`), and a low-CPU Tkinter Living Pearl HUD with optional `pystray` system-tray integration.
- **Living Pearl Orb HUD & Smart Menu Bar** — Compiled Cocoa/Carbon/QuartzCore floating orb (`ui/perla-hud`, ~0% idle CPU) with real-time syllable ripples, auto-flipping glass reply bubble (live streaming captions, 4-bar voice waveform / thinking dots, click-to-copy, hover pause), magnetic edge snapping across restarts, Pearl/Midnight/Aurora themes, contextual emoji badges, hover mini-buttons, and global **`⌥Space`** / **`⌥⇧M`** / **`⌥⇧S`** hotkeys.
- **Hardware AEC, Adaptive Barge-In & Streaming Speech Pipeline** — Uses native macOS CoreAudio `VoiceProcessingIO` (`ui/perla-aec`, automatic PortAudio fallback) + adaptive speaker echo calibration so you can interrupt Perla mid-sentence in ~2 ms on earbuds or speakers. Two-stage RMS + **Silero ONNX VAD** (~5 MB RAM), optional 80 ms streaming **`openWakeWord` KWS** (`wake.kws_model_path`, saving ~480 MB RAM), macOS 26 **`SpeechAnalyzer`** live captions (`ui/perla-stt`) with smart hybrid routing to MLX Whisper (`large-v3-turbo`), partial-aware adaptive endpointing, Bluetooth A2DP-safe `prefer_builtin_mic`, and optional `stt.idle_unload_seconds`.
- **Standalone Streaming Brain + Zero-Disk TTS** — Pure-stdlib SSE streaming straight into an incremental `ClauseSplitter` -> **zero-disk streaming Edge Neural TTS** (`en-IN-NeerjaExpressiveNeural` + automatic Devanagari `hi-IN-SwaraNeural`) -> `sounddevice.OutputStream`, with instant 0 ms cached Roman-Hinglish backchannels (`"Ek second..."`, `"Hmm, dekh rahi hoon..."`). Also supports 100% offline **Qwen3-TTS MLX**, **Kokoro ONNX**, and macOS `say`.
- **True Live PTY Mode (`agy` / `claude`) + Headless Mode (`--headless`)** — Talk hands-free or type normally inside live `agy` or `claude` (with native Claude Code `~/.claude/projects/**/*.jsonl` watcher), or run headless as a menu-bar/tray assistant with opt-in login autostart.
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

### macOS (Apple Silicon)

```bash
# 1. Clone and enter the repository
git clone <your-repo-url> perla
cd perla

# 2. Create a Python 3.12 virtual environment and install in editable mode
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 3. (Optional) Symlink CLI entrypoints into ~/.local/bin
ln -sfn "$PWD/.venv/bin/perla-live" ~/.local/bin/perla-live
ln -sfn "$PWD/.venv/bin/perla-doctor" ~/.local/bin/perla-doctor
ln -sfn "$PWD/.venv/bin/perla-bridge" ~/.local/bin/perla-bridge

# 4. (Optional) Recompile native macOS Swift helpers (pre-built binaries are included in ui/)
swiftc -O ui/PerlaHUD.swift -o ui/perla-hud -framework Cocoa -framework Carbon -framework QuartzCore
swiftc -O ui/PerlaAEC.swift -o ui/perla-aec -framework AudioToolbox -framework CoreAudio -framework Foundation
swiftc -parse-as-library -O ui/PerlaSTT.swift -o ui/perla-stt -framework Speech -framework AVFAudio -framework Foundation
swiftc -parse-as-library -O ui/PerlaMeetingAudio.swift -o ui/perla-meeting-audio -framework ScreenCaptureKit -framework AVFoundation -framework CoreMedia -framework CoreGraphics -framework Foundation

# 5. Check permissions, audio devices, models, and subsystems
perla-doctor

# 6. Start Perla!
perla-live                  # Default backend from config.yaml (agy PTY)
perla-live --backend auto   # Standalone Streaming Brain (groq -> gemini -> nvidia -> ollama)
```

### Windows 10 / 11 (PowerShell)

```powershell
# 1. Install ffmpeg (required for Edge Neural TTS)
winget install Gyan.FFmpeg

# 2. Clone and enter the repository
git clone <your-repo-url> perla
cd perla

# 3. Create a Python 3.12 virtual environment and install Windows dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .

# 4. Run readiness diagnostics (Mic, Faster-Whisper, Silero VAD, Edge TTS, Windows HUD, pywinpty)
.venv\Scripts\perla-doctor.exe

# 5. Start Perla!
.venv\Scripts\perla-live.exe --backend auto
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

### Option 2 — 100% Free & Offline with Ollama (macOS & Windows)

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
- **Restart-Safe Alarms, Timers & Persistent Todos** (`~/.perla/tasks_state.json`)
- **Voice Notes** (`~/.perla/notes.md`), **File Finder**, **Media Controls**, **Weather / Clock / Date / Battery**
- **System Toggles & Window Tiling** (`"dark mode on"`, `"brightness up"`, `"window left half"`, `"volume up"`)
- **Composable Voice Routines** (`"study time"`, `"work start"`, `"break time"`, `~/.perla/routines.yaml`)
- **Zero-OAuth Google Calendar `.ics` Queries**, **Voice Self-Diagnostics**, and **Consent-First Meeting Recording** (local heuristic summary fallback)

---

## CLI Modes & Flags

Perla installs four CLI entrypoints (`perla`, `perla-live`, `perla-doctor`, and `perla-bridge`):

### `perla-live` (alias: `perla`)

```bash
# Standalone Streaming Brain (auto-failover or pinned provider)
perla-live --backend auto
perla-live --backend groq       # or: gemini | nvidia | ollama | openai-compat

# Live Interactive PTY Wrapper (type or speak directly in real CLI TUI)
perla-live --backend agy        # Default from config.yaml
perla-live --backend claude     # Wraps Claude Code + native JSONL session watcher

# Headless Menu-Bar / System-Tray Mode (no terminal PTY attached; uses Standalone Brain)
perla-live --headless
perla-live --headless --backend auto

# Enable the zero-port Telegram phone bridge alongside voice mode
perla-live --backend auto --telegram-bridge

# HUD position, disable HUD, or custom config path
perla-live --position bottom-right   # top-right | right-center | bottom-right | top-left | left-center | bottom-left
perla-live --no-ui
perla-live --config /path/to/config.yaml
```

### `perla-bridge` (Standalone Telegram Phone Bridge)

```bash
# Run the private single-user Telegram text & voice bridge without opening a mic/HUD
perla-bridge
perla-bridge --config /path/to/config.yaml
```

### `perla-doctor` (Diagnostics, MCP Setup & Opt-In Autostart)

```bash
# Full system, permissions, audio, STT/VAD/TTS, HUD, memory, MCP, bridge & log health report
perla-doctor
perla-doctor --json
perla-doctor --no-screen-check

# Opt-in starter MCP server templates (~/.perla/mcp_servers.json, preserves existing entries)
perla-doctor --setup-mcp google mac
perla-doctor --setup-mcp google-calendar duckduckgo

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
  Individual presets also include `obsidian`, `github`, and `duckduckgo`. Templates are added with `"disabled": true` so you enable only what you want.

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

Supports text queries and `.ogg` Opus voice notes (decoded via `ffmpeg` -> STT -> optional Edge-TTS Opus voice replies when `bridge.telegram.voice_replies: true`).

### 8. Voice Self-Diagnostics

Say `"diagnostics chalao"`, `"audio check karo"`, or `"run diagnostics"` anytime to run `perla-doctor` checks safely in-process and hear a concise spoken health summary of your mic, VAD, STT, TTS, and HUD.

---

## Voice Commands & Hotkeys Cheat Sheet

### Wake, Barge-In & Global Hotkeys

| Input / Say | Action |
|---|---|
| `"Hey Perla"` / `"Hey Perla, <request>"` | Wake Perla or speak a one-breath English/Hinglish command |
| *(Speak while Perla is talking)* | **Barge-in** — interrupts playback in ~2 ms and keeps your opening words |
| **`⌥Space`** *(macOS)* / **`Ctrl+Shift+Space`** *(Windows)* | **Push-to-Talk** — talk immediately without wake phrase |
| **`⌥⇧M`** *(macOS)* / **`Ctrl+Shift+M`** *(Windows)* / `"Mute Perla"` | **Global Mute** — pauses mic & stops TTS immediately |
| **`⌥⇧S`** *(macOS)* | **Instant Stop** — stops TTS playback & cancels pending action |
| `"Go to sleep"` / `"So jao"` / `"Bas karo"` / `"Bye Perla"` | Exit follow-up loop and return to quiet standby |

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

---

## Privacy, Security & Async Diagnostic Logs

### Built-In Privacy & Safety Guardrails

- **Secrets Stay Out of `config.yaml`**: API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `NVIDIA_API_KEY`, `OPENAI_API_KEY`), `GOOGLE_CALENDAR_ICS_URL`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_ALLOWED_CHAT_ID` are read strictly from environment variables or `~/.perla/secrets.env` (`chmod 600`).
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
        │  -> 16kHz 1280-sample chunks -> RMS + Silero VAD / KWS (ONNX) │
        └───────────────────────────────┬────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
       [While Speaking: Barge-In]               [Wake / Follow-Up Speech]
       Interrupts playback (~2ms)              macOS 26 SpeechAnalyzer (live)
       & preserves pre-roll audio              + MLX Whisper / Faster-Whisper
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        ▼
        ┌────────────────────────────────────────────────────────────────┐
        │  Instant Local Router (~1ms) · Memory · Routines · Alarms      │
        │  Privacy Guards (Vision / Docs / Web / SafetyGate)             │
        └───────────────────┬───────────────────────┬────────────────────┘
                            ▼                       ▼
        ┌─────────────────────────────────┐  ┌──────────────────────────┐
        │   Standalone Streaming Brain    │  │  Live Interactive PTY    │
        │  Groq/Gemini/NVIDIA/Ollama SSE  │  │  `agy` / `claude` TUI    │
        │  + Local Tools & MCP Write-Lock │  │  + Transcript Watcher    │
        │  + ClauseSplitter + Backchannel │  └────────────┬─────────────┘
        └───────────────┬─────────────────┘               │
                        └────────────────┬────────────────┘
                                         ▼
        ┌────────────────────────────────────────────────────────────────┐
        │ Zero-Disk Streaming Edge TTS (or Qwen3 MLX / Kokoro / say)     │
        │  -> sounddevice / afplay + Floating Living Pearl Orb HUD       │
        └────────────────────────────────────────────────────────────────┘

  Background Daemons: Hot Config Reload · Proactive Companion (Call/DND Gates)
                      Consent-First Meeting Copilot · Zero-Port Telegram Bridge
                      Async Write-Only Logs + LogMaintainer Auto-Cleanup
```

### Project Structure

```text
perla-live/
├── config.yaml                       # Live hot-reloaded configuration
├── pyproject.toml                    # Package metadata & CLI scripts (perla, perla-live, perla-doctor, perla-bridge)
├── scripts/
│   └── verify.sh                     # Fast regression guard (pytest + Swift UI smoke + ruff)
├── ui/
│   ├── PerlaHUD.swift / perla-hud    # Native macOS Living Pearl Orb + Caption Bubble + Menu Bar + Hotkeys
│   ├── PerlaAEC.swift / perla-aec    # Native VoiceProcessingIO hardware AEC helper
│   ├── PerlaSTT.swift / perla-stt    # Native macOS 26 SpeechAnalyzer streaming STT helper
│   └── PerlaMeetingAudio.swift / perla-meeting-audio  # Consent-first ScreenCaptureKit meeting audio helper
├── perla/
│   ├── cli.py                        # CLI entrypoint wrapper forwarding to perla.live_pty.main
│   ├── live_pty.py                   # Interactive PTY + Headless + Standalone Brain voice orchestrator
│   ├── config.py                     # Dataclass YAML + environment variable config loader
│   ├── doctor.py                     # `perla-doctor` diagnostics, --setup-mcp & --install-autostart CLI
│   ├── audio/
│   │   ├── capture.py                # Native-rate capture + resampling + prefer_builtin_mic + WASAPI helpers
│   │   ├── barge_in.py               # Adaptive speaker & headphone voice barge-in detector
│   │   ├── playback.py               # Interruptible playback (afplay / sounddevice zero-disk stream)
│   │   ├── vad.py                    # Local Silero ONNX VAD speech gate
│   │   ├── wake_word.py              # Streaming openWakeWord ONNX detector + Silero/Whisper fallback
│   │   └── cues.py                   # Audio chime cues (ding, send, error)
│   ├── stt/
│   │   ├── apple_speech.py           # macOS 26 SpeechAnalyzer streaming STT + smart hybrid routing
│   │   ├── endpointing.py            # Partial-aware adaptive end-of-turn silence timeout
│   │   ├── whisper_mlx.py            # Apple Silicon MLX Whisper + dual-model cache + idle unload
│   │   └── faster_whisper_engine.py  # Windows/Linux Faster-Whisper + Hinglish filter + idle unload
│   ├── tts/
│   │   ├── edge_tts_engine.py        # Free Microsoft Edge Neural TTS (persistent loop + zero-disk stream)
│   │   ├── backchannels.py           # Instant 0 ms cached Roman-Hinglish backchannels + BackchannelTimer
│   │   ├── qwen3_tts.py              # Offline Apple Silicon MLX Qwen3-TTS (VoiceDesign / CustomVoice)
│   │   ├── kokoro_tts.py             # Offline Kokoro ONNX TTS
│   │   ├── macos_fallback.py         # Built-in macOS `say` fallback
│   │   └── text_cleaner.py           # Markdown/code stripper & sentence splitter for pipelined TTS
│   ├── brain/
│   │   ├── providers.py              # Groq/Gemini/NVIDIA/Ollama/OpenAI-compat registry + secrets.env loader
│   │   ├── streaming_client.py       # Pure-stdlib OpenAI-compatible SSE client with barge-in cancel
│   │   ├── clause_splitter.py        # Incremental token-to-clause splitter for minimum TTFA
│   │   ├── tools.py                  # Safe local tool registry + MCP tool integration
│   │   ├── session.py                # Sliding-window sessions (~/.perla/sessions/) + USER.md/persona builder
│   │   └── engine.py                 # StandaloneBrain with auto-failover cascade & tool-calling loop
│   ├── vision/
│   │   ├── privacy.py                # Strict pre-capture Vision Privacy Guard
│   │   ├── capture.py                # Active-window capture + max-1280px JPEG q82 resize + cleanup
│   │   ├── vision_client.py          # Multimodal Vision cascade (Gemini/NVIDIA/Groq/Ollama/openai-compat)
│   │   └── documents.py              # Zero-heavy-dep PDF/PPTX/XLSX/CSV/TSV/Text reader + active doc finder
│   ├── memory/
│   │   ├── store.py                  # Persistent Personal Memory (USER.md, MEMORY.md, daily logs, SQLite FTS5)
│   │   └── semantic.py               # Hinglish-English bilingual concept/trigram vectors + RRF fusion
│   ├── actions/
│   │   ├── commands.py               # Instant ~1 ms OS controls, weather, file finder, media, window tiling
│   │   ├── calendar_sync.py          # Zero-OAuth Google Calendar .ics parser & upcoming event sync
│   │   ├── routines.py               # Composable voice routines + optional ~/.perla/routines.yaml
│   │   ├── diagnostics.py            # Voice-driven self-diagnostics ("diagnostics chalao")
│   │   └── safety.py                 # SafetyGate (confirmation for risky actions + dry-run mode)
│   ├── mcp/
│   │   ├── client.py                 # Pure-stdlib JSON-RPC 2.0 MCP stdio client & lazy MCPManager
│   │   ├── presets.py                # Google & Mac opt-in MCP presets (`perla-doctor --setup-mcp`)
│   │   └── safety.py                 # Read vs mutating MCP tool write-lock classifier
│   ├── proactive/
│   │   ├── gates.py                  # Call/DND/Focus/mute silence gates (`speak` / `silent_pill` / `suppress`)
│   │   └── scheduler.py              # Morning Briefing, 5-min nudges, 90-min Break Coach & Follow-Ups
│   ├── meetings/
│   │   └── copilot.py                # Consent-first Meeting Copilot, Markdown transcripts & todo sync
│   ├── bridge/
│   │   └── telegram.py               # Zero-port single-user Telegram text/voice bridge + Remote SafetyGate
│   ├── gateway/
│   │   ├── claude_watcher.py         # Native Claude Code JSONL watcher (~/.claude/projects/**/*.jsonl)
│   │   └── multi_cli.py              # Minimal AppleScript execution helper
│   ├── wake/
│   │   └── phrase_detector.py        # Custom wake phrase + phonetic alias matcher
│   ├── ui/
│   │   ├── hud.py                    # Two-way IPC bridge to Perla HUD (macOS Swift / Windows Tkinter)
│   │   └── windows_hud.py            # Low-CPU pure-stdlib Tkinter HUD + Win32 hotkeys + pystray tray
│   └── utils/
│       ├── autostart.py              # Opt-in macOS LaunchAgent & Windows Startup headless launcher helpers
│       ├── context.py                # Active-app, browser tab/Windows UIA URL, YouTube/webpage & rewrite
│       ├── logging_manager.py        # Async non-blocking write-only logs (~/.perla/logs/) + LogMaintainer
│       ├── modes.py                  # Normal / Brief / Study / Focus voice modes + Auto App-Aware Persona
│       ├── notes_timers.py           # Markdown notes, restart-safe alarms/timers & persistent todos
│       ├── latency.py                # Per-turn JSONL latency profiler (~/.cache/perla/latency.jsonl)
│       └── screen.py                 # Screen awareness trigger detection & silent capture
├── assets/                           # Synthesized cue WAV sounds (ding, send, error)
└── tests/                            # Pytest unit, contract, Windows parity, Swift UI & live E2E tests
```

---

## Configuration (`config.yaml` & `~/.perla/secrets.env`)

All runtime settings live in [`config.yaml`](config.yaml) and **hot-reload automatically** while `perla-live` is running (TTS voice/speed, wake phrase, VAD, barge-in, Whisper prompt).

### User Data & State Files (`~/.perla/`)

| Path | Purpose |
|---|---|
| `~/.perla/secrets.env` | Private API keys, `GOOGLE_CALENDAR_ICS_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_CHAT_ID` (`chmod 600`) |
| `~/.perla/memory/` | `USER.md`, `MEMORY.md`, `daily/YYYY-MM-DD.md`, and `memory.db` (FTS5 + bilingual semantic vectors) |
| `~/.perla/tasks_state.json` | Restart-safe alarms/timers and persistent todos |
| `~/.perla/notes.md` | Hands-free Markdown voice notes |
| `~/.perla/routines.yaml` | Optional custom multi-step voice routines |
| `~/.perla/mcp_servers.json` | Opt-in MCP tool server definitions (`perla-doctor --setup-mcp`) |
| `~/.perla/sessions/` | Standalone Brain sliding-window conversation sessions |
| `~/.perla/proactive_state.json` | Proactive companion dedup state & persistent follow-ups |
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
| `PERLA_STT_MODEL` | `stt.model` |
| `PERLA_TTS_ENGINE` | `tts.engine` (`edge` / `qwen3` / `kokoro` / `macos`) |
| `PERLA_TTS_VOICE` | `tts.edge_voice` / `tts.voice` |
| `PERLA_WAKE_PHRASE` | `wake.phrase` |
| `PERLA_LOG_LEVEL` | `logging.level` |
| `PERLA_LOG_DIR` | `logging.dir` |
| `OLLAMA_BASE_URL` / `PERLA_OLLAMA_MODEL` / `PERLA_OLLAMA_VISION_MODEL` | Optional local Ollama host, chat model, and vision model overrides |

---

## Testing & Verification

Perla includes a comprehensive **Unit, Use-Case, Cross-Platform Parity & Compiled Swift UI Regression Suite** plus `ruff` linting:

```bash
# Fast full regression guard (unit + config contracts + compiled Swift HUD smoke + ruff lint)
./scripts/verify.sh

# UI contracts & compiled Swift HUD binary smoke tests only
./scripts/verify.sh --ui

# Full suite PLUS real spoken-audio MLX Whisper wake E2E
./scripts/verify.sh --live
# or directly with pytest:
.venv/bin/pytest -m live

# Run all unit tests verbosely / lint manually
.venv/bin/pytest -v
.venv/bin/ruff check --ignore E501 perla tests

# Check OS permissions, audio devices, models, subsystems & latency summary
perla-doctor
```

### CI/CD

GitHub Actions automates cross-platform validation and tag-based releases:

- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml)** — Runs on every push and PR to `main` (and manually via `workflow_dispatch`):
  - **Lint & Test Matrix** (`ubuntu-latest`, `windows-latest`, `macos-15`, Python 3.12): `ruff check --ignore E501 perla tests` + `pytest -q -m "not live"`.
  - **macOS Swift Helpers** (`macos-15`): compiles `ui/PerlaHUD.swift`, `ui/PerlaAEC.swift`, and `ui/PerlaMeetingAudio.swift` with `swiftc` (and conditionally compiles `ui/PerlaSTT.swift` when a macOS 26+ `SpeechAnalyzer` SDK is available).
  - **Package Build** (`ubuntu-latest`): validates wheel/sdist packaging via `python -m build` and `twine check dist/*`.
- **[`.github/workflows/release.yml`](.github/workflows/release.yml)** — Runs on version tags (`v*`) after passing the lint & test quality gate, builds `.whl` + `.tar.gz` artifacts + `SHA256SUMS.txt`, and publishes a GitHub Release with auto-generated release notes:

```bash
git tag v1.0.0 && git push origin v1.0.0
```

---

## License

MIT License — Copyright (c) 2026 Rewati Raman Prasad. See [LICENSE](LICENSE).
