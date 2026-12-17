# Perla

A lightweight, hands-free, Gemini-Live style voice assistant for **macOS (Apple Silicon)** and **Windows 10/11** that wraps **Antigravity CLI (`agy`)**, **Claude Code (`claude`)**, or any CLI LLM — with a real interactive terminal TUI, Silero VAD, voice barge-in, hot config reload, instant local desktop controls, context awareness, voice modes, notes/timers, and a floating Living Pearl Orb HUD.

---

## Highlights

- **True Live PTY Mode (`perla-live`)** — Runs the real interactive `agy` or `claude` terminal UI in your window. Type normally with your keyboard OR talk hands-free; spoken prompts inject straight into the live TUI and every reply (typed or spoken) is read aloud automatically.
- **Ultra-Light Idle Footprint** — ~0.3%–1% idle CPU on Apple Silicon (M1/M2/M3/M4), zero local LLM RAM, and ~135 MB resident memory.
- **Hands-Free `"Hey Perla"` + One-Breath Hinglish Commands** — Say `"Hey Perla"` or speak directly in one breath (`"Hey Perla, mera code explain karo"`), with automatic primary-model re-decode for non-instant one-breath Hinglish queries, fuzzy/phonetic sleep matching (`"Go to sleep"` / `"So jao"` / `"Bas karo"`), and continuous Gemini-Live follow-up listening.
- **Real-Time Streaming Words + Ultra-Fast Finalization (macOS 26 `SpeechAnalyzer`)** — Streams live partial words straight into the floating HUD bubble as you speak via native on-device `SpeechTranscriber` (`ui/perla-stt`, zero TCC prompts), with `stt.engine: "hybrid"` (live Apple streaming captions + Hinglish-accurate MLX Whisper final), `"apple"` (~110–150 ms ultra-fast finalization with seamless Whisper fallback), or `"whisper"`.
- **Silero ONNX VAD + Audio Pre-Conditioning + Hallucination Filter** — Two-stage RMS + local Silero VAD (~5 MB RAM) blocks fan noise and typing clicks before STT runs; Whisper audio pre-conditioning removes DC offset, filters <80 Hz desk rumble, and normalizes soft speech with gain clamping (max +15.5 dB); per-segment filtering blocks repetition loops, silence phantoms, and stray-script glitches.
- **Adaptive Voice Barge-In + Native macOS Hardware AEC** — Uses Apple's built-in CoreAudio `VoiceProcessingIO` (`ui/perla-aec`, ~3 MB RAM, automatic PortAudio fallback) plus adaptive speaker echo calibration so you can interrupt Perla mid-sentence in ~2 ms on both earbuds and MacBook Speakers while preserving your opening words in a pre-roll buffer.
- **Hot Config Reload** — Edit `config.yaml` (TTS voice, speed, wake phrase, VAD/barge-in thresholds, Whisper prompt) and changes apply live without restarting `perla-live`.
- **Native macOS Living Pearl Orb + Pop-Out AI Reply Bubble + Smart Menu Bar** — Compiled Cocoa/Carbon/QuartzCore floating circle orb (`ui/perla-hud`, ~0% idle CPU, zero square corners) that pulses and radiates sound ripples in real-time sync with every syllable Perla speaks, pops out a website-style glass speech bubble with live 4-bar voice waveform / thinking dots and a 3-line wrapped summary (auto-flipping left/right based on screen position, hover-to-pause auto-tuck, click-to-copy reply, clamping inside menu bar/Dock/multi-monitor bounds), supports direct single-click orb shortcut (Talk / Stop / Unmute), magnetic PiP edge snapping with saved position across restarts, Pearl/Midnight/Aurora theme presets in the Menu Bar, mirrored contextual emoji badges (`🎙️` listening, `✨` thinking, `🔊` speaking, `💻` screen watch, `⚡` instant action, `🔇` muted; badge-free when idle), hover mini buttons (Talk/Mute/Stop/Screen), and global **`⌥Space`** / **`⌥⇧M`** / **`⌥⇧S`** hotkeys.
- **Instant Zero-LLM Everyday OS Mastery (~1 ms)** — `"open Chrome"`, `"kitne baje hain"`, `"aaj kya date hai"`, `"battery kitni bachi hai"`, `"weather batao"` / `"Bengaluru ka weather"` (zero-key Open-Meteo), `"mera resume dhundo"` (Spotlight `mdfind` / Windows search), Spotify/Apple Music controls (`"play music"`, `"next song"`, `"kaunsa gaana chal raha hai"`), dark/light mode, brightness, Do Not Disturb, window tiling (`"window left half"`, `"maximize window"`), `"next tab"`, `"scroll down"`, `"zoom in"`, and `"again"` / `"thoda aur"` execute locally with zero LLM wait.
- **Safety Gate + Dry-Run Desktop Control** — Coordinate clicks (`"click at 500 300"`), typing, shortcuts, and `"lock screen"` pass through a safety gate requiring explicit `"confirm"` before risky actions (lock screen, send, delete, pay, password, sudo), plus `"dry run on/off"` preview mode.
- **Composable Voice Routines (`~/.perla/routines.yaml`)** — Trigger multi-step local workflows with one phrase: `"study time"` / `"padhai shuru karo"` (Study mode + 25-min Pomodoro), `"work start"` / `"kaam shuru karo"` (Brief mode + VS Code & Chrome + battery & pending todos report), `"break time"` / `"relax mode"` (Normal mode + 5-min break timer), `"routines batao"`, plus optional custom YAML routines.
- **Screen Awareness & Privacy-Guarded Multimodal Vision (`"screen dekho"` / `"is error ko samjhao"` / `"what is on my screen"`)** — Runs a strict Vision Privacy Guard BEFORE capturing any pixel (refusing password managers like 1Password/Bitwarden/Keychain Access, sensitive URLs, and banking/OTP/incognito titles). In Standalone Brain mode, captures the active window downscaled to ≤1280px JPEG q82 and streams multimodal answers directly via Gemini (`gemini-2.5-flash`), NVIDIA (`qwen2.5-vl-72b`), Groq (`llama-4-scout`), or Ollama (`qwen2.5vl`); in PTY mode, preserves the safe file-path flow.
- **Zero-Heavy-Dep Local Document Q&A (`"is pdf ko summarize karo"` / `"is slide ko samjhao"` / `"is sheet ka total batao"` / `"summarize this document"`)** — Instantly reads CSV/TSV (with automatic numeric min/max/sum/mean stats), Excel `.xlsx` & PowerPoint `.pptx` (pure-stdlib XML fallback or `openpyxl`/`python-pptx`), PDF (optional `pypdf`/`pypdfium2`/`fitz`/Quartz/`pdftotext`), and text/code files directly from Preview, Finder, Office, or clipboard paths.
- **Streaming KWS (`openWakeWord`), Smart Hybrid STT, Adaptive Endpointing & Lazy Idle Unload** — Supports 80ms/1280-sample streaming ONNX wake-word detection (`wake.kws_model_path`) with rolling pre-roll handoff and optional ~480 MB RAM savings (`skip_wake_model_when_kws_ready`), smart hybrid Apple `SpeechAnalyzer` fast-path (~120ms for clean English, auto-escalating Hinglish/ambiguous speech to Whisper large-v3-turbo), partial-aware adaptive endpointing (~0.50s crisp commands vs ~1.35s mid-thought extensions), and configurable `stt.idle_unload_seconds` to reclaim Whisper RAM when idle.
- **Headless Menu-Bar / Tray Mode (`--headless`), Opt-In Autostart & Full Windows Parity** — Run `perla-live --headless` without attaching a terminal PTY (defaults to Standalone Brain + HUD/tray), install/remove opt-in login startup via `perla-doctor --install-autostart` / `--uninstall-autostart`, trigger voice self-diagnostics (`"diagnostics chalao"` / `"audio check karo"` / `"run diagnostics"`), and enjoy Windows UIA active browser URL extraction, low-CPU persistent Tkinter HUD (~8 FPS idle), zero-dep Win32 global hotkeys (`Ctrl+Shift+Space` / `Ctrl+Shift+M`), and optional `pystray` tray integration.
- **Instant Selected-Text & Active-Tab Context (~30 ms)** — Say `"isko explain karo"`, `"clipboard padho"`, `"fix this error"`, or `"is tab mein kya hai"` to read the active macOS/Windows app, browser tab title/URL (Chrome/Arc/Safari/Brave/Edge), and selected text (or clipboard fallback) directly into your prompt without taking a screenshot.
- **Deep Webpage & YouTube Reader (Pure Stdlib + Privacy Blocklist)** — Say `"is video ko summarize karo"` / `"summarize this video"` / `"is video ke key points"` to extract YouTube captions (`watch?v=`, `youtu.be/`, `shorts/`) with graceful title/URL fallback, or `"is page ko summarize karo"` / `"summarize this article"` / `"read this page"` to strip scripts/nav/footer boilerplate and summarize readable article text — automatically refusing banking, password-manager, auth, checkout, and `localhost` domains (`1password`, `bitwarden`, `paypal`, `stripe`, `hdfcbank`, `accounts.google`, `/login`, `/checkout`, etc.).
- **Draft-First Rewrite (`"isko polite banao"` / `"rewrite this formally"`)** — Reads selected text or clipboard and returns ONLY copy-ready polished text (`"polish this message"`, `"improve this draft"`, `"grammar fix karo"`) while never auto-sending.
- **Voice Modes (`Normal` / `Brief` / `Study` / `Focus`) + Auto App-Aware Persona** — Switch live by voice (`"brief mode on"`, `"study mode on"`, `"focus mode on"`, `"normal mode"`) or from the Smart Menu Bar. In `Normal` mode with `conversation.auto_persona: true`, Perla automatically adapts tone to your frontmost app (Coding: VS Code/Cursor/Terminal/PowerShell -> concise & technical; Study: Obsidian/Notion/Preview/Anki -> simple Hinglish/English explanations; Communication: Mail/Slack/WhatsApp/Discord -> draft-first & polite), while explicit manual modes always take priority.
- **Hands-Free Voice Notes, Restart-Safe Alarms & Persistent Todos (~1 ms)** — Say `"note save karo..."` / `"read my notes"` (`~/.perla/notes.md`), `"kal subah 8 baje yaad dilana..."` / `"set an alarm for 7:30 am"` / `"10 minute baad yaad dilana..."` (persisted atomically in `~/.perla/tasks_state.json` so future alarms automatically re-arm across restarts!), and `"todo add karo..."` / `"mere tasks batao"` / `"todo done 1"`.
- **Persistent Local Personal Memory (`~/.perla/memory/`)** — Say `"yaad rakhna ..."` / `"remember that ..."`, `"mere baare mein kya yaad hai"` / `"what do you remember about ..."`, or `"bhool jao ..."` / `"forget that"` to save, recall, and forget long-term facts stored as clean Markdown (`USER.md`, `MEMORY.md`, `daily/YYYY-MM-DD.md`) + a stdlib SQLite FTS5 index (`memory.db`) with secret/OTP/API-key guardrails and automatic `<3 ms` lean prompt context injection.
- **`perla-doctor` & Latency Profiler** — One-command macOS permission/audio/model readiness check plus per-turn millisecond latency tracking (`~/.cache/perla/latency.jsonl`).
- **Bluetooth & CoreAudio Bulletproof** — Uses native macOS `afplay` for speaker playback, `blocksize=0` native-rate capture, automatic `prefer_builtin_mic` routing (keeps AirPods/Bluetooth earbuds in crisp A2DP stereo without `PaMacCore AUHAL err='-50'`), and clean C-stderr logging (`~/.cache/perla/perla-live.log`).
- **Free Pluggable TTS (Hinglish & English)** — **Edge Neural TTS** (`edge`, 0 MB RAM, `en-IN-NeerjaExpressiveNeural` with Hinglish phonetic normalization & automatic `hi-IN-SwaraNeural` routing for Devanagari chunks, plus `en-IN-NeerjaNeural` / `en-US-AvaMultilingualNeural`), **Qwen3-TTS MLX** (`qwen3`, 100% offline expressive VoiceDesign on Apple Silicon), **Kokoro ONNX** (`kokoro`), and macOS `say` fallback.

---

## Architecture (`perla-live`)

```text
                       [MacBook / Bluetooth Mic]
                                  │
                                  ▼
             ┌─────────────────────────────────────────┐
             │ AudioCapture (48kHz native, blocksize=0) │
             │   -> clean 16kHz exact 1280-sample chunks│
             └────────────────────┬────────────────────┘
                                  │
                                  ▼
             ┌─────────────────────────────────────────┐
             │   Two-Stage Speech Gate (~1% idle CPU)  │
             │   RMS floor  ──►  Silero ONNX VAD       │
             └────────────────────┬────────────────────┘
                                  │
                     ┌────────────┴────────────┐
                     ▼                         ▼
        [While Speaking: Barge-In]   [Idle / Follow-up]
         Stops afplay (~2ms) +        MLX Whisper STT
         keeps pre-roll audio         + Hallucination Filter
                     │                         │
                     └────────────┬────────────┘
                                  ▼
               Injects prompt into live `agy`/`claude` PTY
               (keyboard input & TUI work normally!)
                                  │
                                  ▼
               Transcript watcher (`transcript.jsonl`)
                                  │
                                  ▼
               Text Cleaner -> Pipelined TTS (Edge / Qwen3 / Kokoro)
                                  │
                                  ▼
               Native macOS `afplay` + Floating Pearl Orb HUD
```

Also running in the background:
- **Hot Config Watcher (`perla-config`)** — Polls `config.yaml` mtime every 1s (~0% CPU) and live-reloads TTS, STT prompt, wake phrase, VAD, and barge-in settings.

---

## Requirements

- **macOS on Apple Silicon** (M1, M2, M3, M4 or newer) **or Windows 10 / 11** (CPU `int8` or NVIDIA CUDA `float16`)
- **Python 3.10–3.13** (recommended: Python 3.12 via [`uv`](https://docs.astral.sh/uv/))
- **`ffmpeg`** (`brew install ffmpeg` on macOS, `winget install Gyan.FFmpeg` on Windows) — required for Edge Neural TTS decoding
- At least one CLI agent installed: **[Antigravity CLI (`agy`)](https://antigravity.google)**, **[Claude Code (`claude`)](https://docs.anthropic.com/en/docs/claude-code)**, or any custom CLI
- Microphone permission granted to your terminal app (*macOS: System Settings → Privacy & Security → Microphone*; *Windows: Settings → Privacy & security → Microphone*)

---

## Quick Start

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

# 4. (Optional) Recompile native macOS Swift helpers (HUD, Hardware AEC, Streaming STT)
swiftc -O ui/PerlaHUD.swift -o ui/perla-hud -framework Cocoa -framework Carbon -framework QuartzCore
swiftc -O ui/PerlaAEC.swift -o ui/perla-aec -framework AudioToolbox -framework CoreAudio -framework Foundation
swiftc -parse-as-library -O ui/PerlaSTT.swift -o ui/perla-stt -framework Speech -framework AVFAudio -framework Foundation

# 5. Start Perla Live!
perla-live
```

### Windows Setup (Windows 10 / 11)

Perla automatically switches to **Faster-Whisper (CTranslate2)** (CUDA `float16` if available, else CPU `int8`), **Windows ConPTY (`pywinpty`)**, **`sounddevice`** playback, **Pillow** silent screen capture, **`pyautogui`** desktop controls, and the pure-stdlib **Tkinter Living Pearl Orb HUD** on Windows:

```powershell
# 1. Install ffmpeg (required for Edge Neural TTS)
winget install Gyan.FFmpeg

# 2. Clone and enter the repository
git clone <your-repo-url> perla
cd perla

# 3. Create a Python 3.12 virtual environment and install platform-appropriate deps
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .

# 4. Run diagnostics (checks Mic, Faster-Whisper, Silero VAD, Edge TTS, Windows HUD, pywinpty, CLI)
.venv\Scripts\perla-doctor.exe

# 5. Start Perla Live!
.venv\Scripts\perla-live.exe
```

### CLI Options

```bash
# Live interactive `agy` TUI + hands-free voice + HUD (recommended)
perla-live

# Wrap Claude Code instead of agy
perla-live --backend claude

# Move HUD orb or disable HUD
perla-live --position bottom-right
perla-live --no-ui

# Run readiness & latency diagnostics
perla-doctor
```

---

## Voice Controls

| Say this | Action |
|---|---|
| `"Hey Perla"` | Wake Perla and start listening |
| `"Hey Perla, <your request>"` | One-breath command (no pause needed) |
| **`⌥Space`** (Option+Space) | **Push-to-Talk** — talk immediately without saying `"Hey Perla"` |
| **`⌥⇧S`** (Option+Shift+S) | **Instant Stop** — stops TTS playback and cancels pending action |
| **`⌥⇧M`** (Option+Shift+M) or menu bar / `"Mute Perla"` | **Global Mute** — pauses mic & stops TTS immediately during calls |
| `"Open Chrome"` / `"Next tab"` / `"Scroll down"` / `"Zoom in"` / `"Again"` | **Instant local commands (~1 ms)** — zero LLM delay |
| `"Kitne baje hain"` / `"Aaj kya date hai"` / `"Battery kitni bachi hai"` | **Instant local status (~1–10 ms)** — local clock, date, and battery percentage/remaining time |
| `"Weather batao"` / `"Weather in Mumbai"` / `"Bengaluru ka weather"` | **Zero-API-key Weather** — live Open-Meteo summary with graceful offline fallback |
| `"Mera resume dhundo"` / `"Find file budget open"` | **Voice File Finder** — Spotlight `mdfind` (macOS) / fast search under Desktop, Documents & Downloads |
| `"Play music"` / `"Pause music"` / `"Next song"` / `"Kaunsa gaana chal raha hai"` | **Media Control** — Spotify / Apple Music on macOS, system media keys on Windows |
| `"Dark mode on"` / `"Brightness up"` / `"DND on"` / `"Window left half"` / `"Lock screen"` | **System Toggles & Window Tiling** (`lock screen` gated by SafetyGate `"confirm"`) |
| `"Study time"` / `"Work start"` / `"Break time"` / `"Routines batao"` | **Composable Voice Routines** — multi-step local workflows (extensible via `~/.perla/routines.yaml`) |
| `"Dry run on"` / `"Dry run off"` | Preview desktop actions without touching mouse/keyboard |
| `"Screen dekho"` / `"Check my screen"` / `"Yeh error dekho"` | **Screen awareness** — takes a silent screenshot and inspects your screen |
| `"Isko explain karo"` / `"Clipboard padho"` / `"Is tab mein kya hai"` | **Fast active context (~30 ms)** — reads active app, tab title/URL, and clipboard/selection |
| `"Is video ko summarize karo"` / `"Summarize this video"` / `"Is video ke key points"` | **YouTube Video Reader** — extracts captions from active YouTube tab (`watch`, `youtu.be`, `shorts`) with graceful fallback |
| `"Is page ko summarize karo"` / `"Summarize this article"` / `"Read this page"` | **Deep Webpage Reader** — extracts clean article text (auto-blocks banking/password/login/checkout/`localhost` URLs for privacy) |
| `"Isko polite banao"` / `"Rewrite this formally"` / `"Polish this message"` / `"Grammar fix karo"` | **Draft-First Rewrite** — polishes selected/clipboard text ready to copy; never auto-sends |
| `"Brief mode on"` / `"Study mode on"` / `"Focus mode on"` / `"Normal mode"` | Switch Perla's response style & follow-up behavior live (manual modes always override `auto_persona`) |
| `"Note save karo ..."` / `"Read my notes"` | Append or read Markdown voice notes (`~/.perla/notes.md`) |
| `"Yaad rakhna ..."` / `"Remember that ..."` / `"Mere baare mein kya yaad hai"` / `"Forget that"` | **Personal Memory (~1 ms)** — save, recall, or forget long-term facts (`~/.perla/memory/`) with auto-context injection |
| `"10 minute baad yaad dilana ..."` / `"Kal subah 8 baje alarm lagao"` / `"Timers check karo"` | **Restart-safe alarms & timers** — persisted in `~/.perla/tasks_state.json`, auto-restored on startup |
| `"Todo add karo ..."` / `"Mere tasks batao"` / `"Todo done 1"` | **Persistent Todos** — add, list, and complete tasks by index or text (`~/.perla/tasks_state.json`) |
| *(Speak while Perla is talking)* | **Barge-in** — stops playback immediately and listens |
| `"Go to sleep"` / `"Stop"` / `"Ruko"` / `"Bye Perla"` | Exit follow-up loop and return to quiet standby |
| `"Volume up"` / `"Volume down"` / `"Mute"` / `"Unmute"` | Instant macOS volume control (zero LLM delay) |

---

## Using Perla Without Any Paid Subscription (macOS & Windows)

Perla does **not** lock you into any paid AI plan. Whisper/Faster-Whisper STT, Silero VAD, Edge Neural TTS, Qwen3-TTS MLX, Kokoro ONNX, Personal Memory, and all local OS controls are **100% free**. Choose any of the four zero-subscription LLM options below on **both macOS and Windows 10/11**:

### Option 1 — 100% Free & Offline with Ollama (macOS & Windows)

Run a local open-weight model completely offline with zero API keys and zero usage limits:

**macOS:**
```bash
brew install ollama
ollama serve &
ollama pull qwen2.5:7b
```

**Windows (PowerShell):**
```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:7b
```

Add the `ollama` backend to your `config.yaml`:
```yaml
gateway:
  active_backend: "ollama"
  backends:
    ollama:
      kind: "custom"
      binary: "ollama"
      command_template: ["{bin}", "run", "qwen2.5:7b", "{prompt}"]
      aliases: ["local", "ollama", "qwen"]
```

Launch Perla with Ollama:
```bash
# macOS
perla-live --backend ollama

# Windows (PowerShell)
.venv\Scripts\perla-live.exe --backend ollama
```

### Option 2 — NVIDIA NIM Free API (`build.nvidia.com`)

Get free developer API credits at **[build.nvidia.com](https://build.nvidia.com)** using NVIDIA's OpenAI-compatible endpoint (`https://integrate.api.nvidia.com/v1`) for flagship models like **Llama 3.3 70B** (`meta/llama-3.3-70b-instruct`), **Qwen**, and **DeepSeek** — zero local GPU RAM required:

**macOS (zsh/bash):**
```bash
export NVIDIA_API_KEY="nvapi-your-free-key-here"
```

**Windows (PowerShell):**
```powershell
# Current terminal session
$env:NVIDIA_API_KEY = "nvapi-your-free-key-here"
# Or persist across restarts
setx NVIDIA_API_KEY "nvapi-your-free-key-here"
```

Add a lightweight custom CLI backend in `config.yaml` (uses Python's built-in `urllib` — zero extra pip packages):
```yaml
gateway:
  active_backend: "nvidia"
  backends:
    nvidia:
      kind: "custom"
      binary: "python3" # use "python" on Windows
      command_template:
        - "{bin}"
        - "-c"
        - "import json,os,sys,urllib.request; req=urllib.request.Request('https://integrate.api.nvidia.com/v1/chat/completions', data=json.dumps({'model':'meta/llama-3.3-70b-instruct','messages':[{'role':'user','content':sys.argv[1]}]}).encode(), headers={'Authorization':'Bearer '+os.environ['NVIDIA_API_KEY'],'Content-Type':'application/json'}); print(json.loads(urllib.request.urlopen(req).read())['choices'][0]['message']['content'])"
        - "{prompt}"
      aliases: ["nvidia", "nim", "llama"]
```

### Option 3 — Standalone Streaming Brain (Groq, Google Gemini AI Studio, NVIDIA NIM, Ollama)

Perla includes a built-in **Standalone Streaming Brain** (`perla/brain/`) — zero external CLI PTY needed, pure-stdlib SSE streaming directly into an incremental `ClauseSplitter` -> **zero-disk streaming Edge TTS** -> **zero-disk `sounddevice.OutputStream`** playback + instant 0 ms cached Roman-Hinglish backchannels (`"Ek second..."`, `"Hmm, dekh rahi hoon..."`) + safe local tools (memory, todos, timers, weather, file search, clipboard, webpage/YouTube reader).

**Get free API keys (zero local GPU RAM required):**
- **Groq Cloud** — **[console.groq.com](https://console.groq.com)** (`GROQ_API_KEY`, `llama-3.3-70b-versatile`)
- **Google Gemini AI Studio** — **[aistudio.google.com](https://aistudio.google.com)** (`GEMINI_API_KEY`, `gemini-2.5-flash`)
- **NVIDIA NIM** — **[build.nvidia.com](https://build.nvidia.com)** (`NVIDIA_API_KEY`, `meta/llama-3.3-70b-instruct`)

**1. Store free API keys safely in `~/.perla/secrets.env`** *(never store keys in `config.yaml`!)*:
```bash
mkdir -p ~/.perla
cat <<'EOF' > ~/.perla/secrets.env
GROQ_API_KEY="gsk_your_free_groq_key"
GEMINI_API_KEY="AIza_your_free_gemini_key"
NVIDIA_API_KEY="nvapi-your_free_nvidia_key"
EOF
chmod 600 ~/.perla/secrets.env
```
*(Or export `GROQ_API_KEY` / `GEMINI_API_KEY` / `NVIDIA_API_KEY` / `OPENAI_API_KEY` as normal environment variables on macOS or Windows PowerShell.)*

**2. Launch Standalone Streaming Mode:**
```bash
# Auto failover cascade (groq -> gemini -> nvidia -> local ollama)
perla-live --backend auto

# Or pin a specific provider directly
perla-live --backend groq
perla-live --backend gemini
perla-live --backend nvidia
perla-live --backend ollama

# PTY wrapper modes remain unchanged (including live Claude Code JSONL watcher!)
perla-live --backend agy
perla-live --backend claude
```

### Option 4 — Zero-LLM Local-Only Mode

Even with **no LLM backend, no subscription, and no API key at all**, Perla's ~1 ms local engine works completely offline/locally on both macOS and Windows for:
- **Personal Memory** (`"yaad rakhna..."`, `"mere baare mein kya yaad hai"`, `"bhool jao..."` — Markdown + SQLite FTS5)
- **Restart-Safe Alarms, Timers & Persistent Todos** (`"10 minute baad yaad dilana..."`, `"kal subah 8 baje alarm"`, `"todo add karo..."`, `"todo done 1"`)
- **Voice Notes** (`"note save karo..."`, `"read my notes"`)
- **Voice File Finder** (`"mera resume dhundo"`, Spotlight `mdfind` / Windows folder search)
- **Spotify / Apple Music / Media Controls** (`"play music"`, `"next song"`, `"kaunsa gaana chal raha hai"`)
- **Weather, Clock, Date & Battery** (`"weather batao"` via zero-key Open-Meteo, `"kitne baje hain"`, `"battery kitni bachi hai"`)
- **System Toggles & Window Tiling** (`"dark mode on"`, `"brightness up"`, `"window left half"`, `"volume up"`)
- **Composable Voice Routines** (`"study time"`, `"work start"`, `"break time"`, custom `~/.perla/routines.yaml`)

---

## Everyday Superpowers (MCP, Google Calendar, Proactive, Meetings & Telegram Bridge)

### 1. Built-In MCP Tool Servers (`~/.perla/mcp_servers.json`) + Google Calendar Sync

Perla includes a pure-stdlib **JSON-RPC 2.0 MCP `stdio` client** (`perla/mcp/`) with automatic **SafetyGate write-locks** (read tools like `list_*`, `get_*`, `search_*`, `read_*` run hands-free; mutating tools like `send_*`, `delete_*`, `create_*`, `update_*` require explicit confirmation unless allowlisted).

```bash
# One-command opt-in templates for Google (Calendar, Gmail, Drive) + Mac apps (Calendar, Reminders, Notes, Mail)
perla-doctor --setup-mcp google mac

# Or individual presets (apple-calendar, apple-reminders, apple-notes, apple-mail, google-calendar, gmail, google-drive, obsidian, github, duckduckgo)
perla-doctor --setup-mcp google-calendar duckduckgo
```

**10-Second Zero-OAuth Google Calendar Sync** (feeds `"aaj ki meetings batao"` / `"google calendar check karo"`, Morning Briefing, and 5-minute pre-meeting nudges):
1. In Google Calendar -> Settings -> your calendar -> **Secret address in iCal format** (`.ics` URL).
2. Add it safely to `~/.perla/secrets.env` *(never in `config.yaml`!)*:
```bash
echo 'GOOGLE_CALENDAR_ICS_URL="https://calendar.google.com/calendar/ical/.../private-.../basic.ics"' >> ~/.perla/secrets.env
```

### 2. Hybrid Hinglish-English Semantic Memory (`USER.md` + RRF)

- Customize `~/.perla/memory/USER.md` (unfilled placeholders are automatically ignored; filled fields auto-inject cleanly into prompts).
- Combines SQLite `FTS5` BM25 + persisted bilingual Hinglish↔English concept/trigram cosine vectors (`memory_vectors`) via **Reciprocal Rank Fusion (RRF)** so saving `"Yaad rakhna mujhe subah 10 baje se pehle meetings pasand nahi"` surfaces automatically when you ask `"Schedule a 9am call"`.

### 3. Respectful Proactive Companion (`proactive:` in `config.yaml`)

- **Call & DND Silence Gates**: Detects macOS Focus/DND, Windows Focus Assist, Focus mode, and active calls (`Zoom`, `Google Meet`, `Teams`, `FaceTime`, `Discord`, `Webex`, `Slack Huddle`) — degrading to a quiet HUD pill instead of speaking over you (or suppressing completely when muted).
- **Morning Briefing** (`"morning briefing"`, `"aaj ka plan batao"`): once/day weather + top 3 todos + reminders + Google Calendar events.
- **5-Min Pre-Meeting Nudge**, **90-Min Deep-Work Break Coach**, and **Persistent Follow-Ups** (`"shaam ko yaad dilana ..."` / `"follow up later ..."`).

### 4. Consent-First Local Meeting Copilot (`meetings:` in `config.yaml`)

- **Strict Consent Rule**: Perla NEVER auto-records silently. Start explicitly with `"meeting record karo"` / `"start meeting recording"`, stop & summarize with `"meeting stop karo"` (writes timestamped Markdown + Summary, Decisions, and Action Items to `~/.perla/meetings/YYYY-MM-DD-<slug>.md` using macOS ScreenCaptureKit `ui/perla-meeting-audio` or Windows WASAPI/mic fallback), and sync extracted action items straight into your todos with `"action items add karo"`.

### 5. "Perla Anywhere" — Zero-Port Single-User Telegram Phone Bridge

Chat or send voice notes to your computer's Perla from your phone with **zero open ports** (outbound HTTPS long-polling), strict single-user `chat_id` whitelist, and Remote `SafetyGate` (blocks shell/lock/shutdown/destructive actions remotely):

```bash
# 1. Add BotFather token & your numeric Telegram chat ID to ~/.perla/secrets.env (NEVER config.yaml!)
cat <<'EOF' >> ~/.perla/secrets.env
TELEGRAM_BOT_TOKEN="123456789:your_botfather_token"
TELEGRAM_ALLOWED_CHAT_ID="your_numeric_chat_id"
EOF

# 2. Run standalone OR alongside perla-live
perla-bridge
# or:
perla-live --backend auto --telegram-bridge
```

---

## Diagnostic Logs & Automatic Background Cleanup

Perla writes **100% non-blocking, async, write-only diagnostic logs** under `~/.perla/logs/` purely for troubleshooting issues later (never pulled into LLM prompts, memory, or runtime logic):

- **`~/.perla/logs/perla.log`** — Human-readable rotating log (`QueueHandler` -> background `QueueListener` -> `RotatingFileHandler`, automatic API-key/token redaction).
- **`~/.perla/logs/events.jsonl`** — Structured JSONL diagnostic events written asynchronously via a bounded background queue (drops silently if full so voice/STT/LLM/TTS never block).
- **`LogMaintainer` background daemon** — Runs at startup and every `cleanup_interval_minutes` (default `60` min) to automatically delete logs and stale temp captures (`perla_screen_*`, `perla_tts_*`) older than `retention_days` (default `7` days), enforce `max_total_mb` (default `25` MB), and atomically trim `events.jsonl` and `~/.cache/perla/latency.jsonl`.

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
# Quick log inspection when diagnosing an issue
tail -n 40 ~/.perla/logs/perla.log
tail -n 20 ~/.perla/logs/events.jsonl
perla-doctor
```

---

## Configuration (`config.yaml`)

All settings live in `config.yaml` and **hot-reload automatically** while `perla-live` is running.

### Environment Variable Overrides

| Variable | Overrides |
|---|---|
| `PERLA_BACKEND` | `gateway.active_backend` |
| `PERLA_BRAIN_PROVIDER` | `brain.provider` (`auto` / `groq` / `gemini` / `nvidia` / `ollama` / `openai-compat`) |
| `PERLA_BRAIN_MODEL` | `brain.model` |
| `PERLA_STT_ENGINE` | `stt.engine` (`hybrid` / `apple` / `whisper`) |
| `PERLA_STT_MODEL` | `stt.model` |
| `PERLA_TTS_ENGINE` | `tts.engine` |
| `PERLA_TTS_VOICE` | `tts.edge_voice` / `tts.voice` |
| `PERLA_WAKE_PHRASE` | `wake.phrase` |
| `PERLA_LOG_LEVEL` | `logging.level` |
| `PERLA_LOG_DIR` | `logging.dir` |

---

## Project Structure

```text
perla/
├── config.yaml                       # Live hot-reloaded configuration
├── pyproject.toml                    # Package metadata & CLI entrypoints (perla-live, perla-doctor)
├── ui/
│   ├── PerlaHUD.swift                # Native macOS Living Pearl Orb + Live Caption Bubble + Menu Bar + Hotkeys
│   ├── perla-hud                     # Compiled macOS HUD binary
│   ├── PerlaAEC.swift                # Native VoiceProcessingIO hardware AEC helper
│   ├── perla-aec                     # Compiled macOS AEC binary
│   ├── PerlaSTT.swift                # Native macOS 26 SpeechAnalyzer / SpeechTranscriber streaming helper
│   ├── perla-stt                     # Compiled macOS streaming STT binary
│   ├── PerlaMeetingAudio.swift       # Native macOS ScreenCaptureKit consent-first meeting audio helper
│   └── perla-meeting-audio           # Compiled macOS meeting audio helper
├── perla/
│   ├── live_pty.py                   # Interactive PTY wrapper (perla-live) + barge-in + hot reload
│   ├── config.py                     # Dataclass YAML + env config loader
│   ├── doctor.py                     # `perla-doctor` readiness & latency CLI
│   ├── audio/
│   │   ├── capture.py                # Native-rate blocksize=0 capture + linear resampling + prefer_builtin_mic
│   │   ├── playback.py               # Native macOS afplay interruptible playback
│   │   ├── vad.py                    # Local Silero ONNX VAD speech detector
│   │   ├── wake_word.py              # Streaming openWakeWord ONNX detector + Silero/Whisper fallback
│   │   └── cues.py                   # Audio chime cues (ding, send, error)
│   ├── stt/
│   │   ├── apple_speech.py           # Native macOS 26 SpeechAnalyzer streaming STT + smart hybrid routing
│   │   ├── endpointing.py            # Partial-aware adaptive end-of-turn silence timeout
│   │   ├── faster_whisper_engine.py  # Windows/Linux Faster-Whisper + Hinglish filter + idle unload
│   │   └── whisper_mlx.py            # Apple Silicon MLX Whisper + dual-model cache + idle unload
│   ├── vision/
│   │   ├── privacy.py                # Strict pre-capture Vision Privacy Guard (password/banking/OTP blocker)
│   │   ├── capture.py                # Active-window capture + max-1280px JPEG q82 resize + temp cleanup
│   │   ├── vision_client.py          # Multimodal Vision cascade (Gemini/NVIDIA/Groq/Ollama/mlx-vlm)
│   │   └── documents.py              # Zero-heavy-dep CSV/TSV/XLSX/PPTX/PDF/Text reader + active doc finder
│   ├── tts/
│   │   ├── backchannels.py           # Instant 0 ms cached Roman-Hinglish backchannels + BackchannelTimer
│   │   ├── edge_tts_engine.py        # Free Microsoft Edge Neural TTS (persistent loop + zero-disk streaming)
│   │   ├── qwen3_tts.py              # Local Apple Silicon MLX Qwen3-TTS (VoiceDesign / CustomVoice)
│   │   ├── kokoro_tts.py             # Optional 100% offline Kokoro ONNX TTS
│   │   ├── macos_fallback.py         # Built-in macOS `say` fallback
│   │   └── text_cleaner.py           # Strips markdown/code & splits sentences for pipelined TTS
│   ├── brain/
│   │   ├── providers.py              # Groq/Gemini/NVIDIA/Ollama/OpenAI-compat registry + ~/.perla/secrets.env
│   │   ├── streaming_client.py       # Pure-stdlib OpenAI-compatible SSE client with instant barge-in cancel
│   │   ├── clause_splitter.py        # Incremental token-to-clause splitter for minimum TTFA
│   │   ├── tools.py                  # Safe local tool registry (memory, todos, timers, weather, files, web)
│   │   ├── session.py                # Sliding-window sessions (~/.perla/sessions/) + USER.md/persona builder
│   │   └── engine.py                 # StandaloneBrain with auto-failover cascade & tool-calling loop
│   ├── actions/
│   │   ├── calendar_sync.py          # Zero-OAuth Google Calendar .ics parser & upcoming event sync
│   │   ├── commands.py               # Instant zero-LLM OS controls, weather, file finder, media, tiling (~1 ms)
│   │   ├── diagnostics.py            # Voice-driven self-diagnostics ("diagnostics chalao" / "run diagnostics")
│   │   ├── routines.py               # Composable voice routines + optional ~/.perla/routines.yaml
│   │   └── safety.py                 # Safety gate (risky action confirmation + dry-run mode)
│   ├── mcp/
│   │   ├── client.py                 # Pure-stdlib JSON-RPC 2.0 MCP stdio client & lazy MCPManager
│   │   ├── presets.py                # Google & Mac opt-in MCP server presets (`perla-doctor --setup-mcp`)
│   │   └── safety.py                 # Read vs mutating MCP tool write-lock classifier
│   ├── proactive/
│   │   ├── gates.py                  # Call/DND/Focus/mute respect gate (`speak` / `silent_pill` / `suppress`)
│   │   └── scheduler.py              # Morning Briefing, 5-min nudges, Break Coach, persistent Follow-Ups
│   ├── meetings/
│   │   └── copilot.py                # Consent-first local Meeting Copilot, Markdown transcripts & todo sync
│   ├── bridge/
│   │   └── telegram.py               # Zero-port single-user Telegram text/voice bridge + Remote SafetyGate
│   ├── wake/
│   │   └── phrase_detector.py        # Custom wake phrase + phonetic alias matcher
│   ├── memory/
│   │   ├── semantic.py               # Hinglish-English bilingual concept/trigram vectors + RRF fusion
│   │   └── store.py                  # Persistent local Personal Memory (Markdown + SQLite FTS5 + USER.md)
│   ├── gateway/
│   │   ├── claude_watcher.py         # Native Claude Code session JSONL watcher (~/.claude/projects/**/*.jsonl)
│   │   └── multi_cli.py              # Minimal AppleScript execution helper
│   ├── ui/
│   │   ├── hud.py                    # Two-way IPC bridge to Perla HUD (macOS Swift / Windows Tkinter)
│   │   └── windows_hud.py            # Lightweight pure-stdlib Tkinter Living Pearl Orb HUD for Windows
│   └── utils/
│       ├── autostart.py              # Opt-in macOS LaunchAgent & Windows Startup headless launcher helpers
│       ├── context.py                # Fast active-app, browser tab/Windows UIA URL, YouTube/webpage & rewrite
│       ├── logging_manager.py        # Async non-blocking write-only logs (~/.perla/logs/) + LogMaintainer cleanup
│       ├── modes.py                  # Normal / Brief / Study / Focus voice modes + Auto App-Aware Persona
│       ├── notes_timers.py           # Markdown voice notes + concurrent macOS notification timers
│       ├── latency.py                # Per-turn JSONL latency profiler
│       └── screen.py                 # Screen awareness trigger detection & screencapture
├── assets/                           # Clean-room synthesized cue WAV sounds
└── tests/                            # Pytest test suite
```

---

## Development & Testing

```bash
# Run the full test suite
.venv/bin/pytest -v

# Check macOS permissions, audio devices, models, and latency
perla-doctor

# Lint with ruff
.venv/bin/ruff check perla/ tests/
```

---

## Testing & Regression Guard

Perla ships with a full **Use-Case & UI Regression Contract Suite** (`tests/test_perla.py` + `tests/test_use_cases.py`) plus an automatic `pre-commit` guard so new features never break existing settings, wake-word accuracy, voice modes, or the compiled macOS Swift HUD:

```bash
# Run all fast unit, config-contract, and compiled Swift UI smoke tests (~6s)
./scripts/verify.sh

# Run only UI contracts & compiled Swift HUD binary smoke tests (left/right/themes)
./scripts/verify.sh --ui

# Run full suite PLUS real spoken-audio "Hey Perla" MLX Whisper wake E2E
./scripts/verify.sh --live
```

---

## License

MIT License — Copyright (c) 2026 Rewati Raman Prasad. See [LICENSE](LICENSE).
