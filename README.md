# CORTEX Voice Stack

Local-first voice intelligence for Windows 11 + WSL2 on RTX 4060 Laptop (8GB VRAM).
Three layers: **conversation**, **dictation**, and **meeting transcription** — all running on your hardware, zero cloud dependency.

```
 Human ←→ Computer    Agent ←→ Human    Agent ←→ Agent
    ↕                    ↕                  ↕
   STT/TTS            wake word         message bus
    ↕                    ↕                  ↕
   LLM (Ollama)      voice commands     @on_message
```

---

## Quickstart (3 commands)

```bash
# 1. Install everything
./install.sh

# 2. Start the stack (auto-starts Ollama, pulls models, checks VRAM)
python -m src.cli up

# 3. Start talking
python -m src.cli conversation
```

That's it. Say **"Hey Jarvis"** (or your custom wake word) and start talking.

---

## Prerequisites

| Requirement | How to get it |
|---|---|
| WSL2 Ubuntu | `wsl --install` from PowerShell |
| Python 3.11+ | `sudo apt install python3.11 python3.11-venv` |
| CUDA driver | [NVIDIA WSL2 driver](https://developer.nvidia.com/cuda/wsl) |
| Ollama | `curl -fsSL https://ollama.com/install.sh \| sh` |
| HF Token (optional) | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — needed for speaker diarization |

---

## CLI Reference

Every command auto-handles dependencies. Ollama not running? It starts it. Model not pulled? It pulls it. VRAM too low? It warns you before loading.

```bash
cortex up                              # Start Ollama + verify models
cortex status                          # Show what's running, VRAM, warnings
cortex conversation                    # Hands-free voice loop (wake word on)
cortex conversation --no-wake          # Always-listen mode (no wake word)
cortex meeting process recording.wav   # Transcribe + diarize + summarize
cortex meeting process rec.wav --no-diarize --no-summary
cortex meeting watch                   # Auto-process Meetily exports
cortex agents                          # List registered agents
cortex commands                        # List registered voice commands
cortex env                             # Check environment readiness
cortex down                            # Shut everything down
```

> **Note:** If not installed as a package, use `python -m src.cli` instead of `cortex`.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         cortex CLI                                  │
│                    (python -m src.cli)                               │
├─────────────────────────────────────────────────────────────────────┤
│                       Orchestrator                                  │
│   Auto-start Ollama │ VRAM gating │ Mode switching │ Agent registry │
├──────────┬──────────┴──────────┬──────────────────┬─────────────────┤
│ Layer 1  │     Layer 2         │     Layer 3       │   Decorators    │
│ Convers. │     Dictation       │     Meetings      │   & Agents      │
│          │                     │                   │                 │
│ Wake  →  │  OpenWhispr         │ Meetily (live)    │ @voice_command  │
│ STT   →  │  (Windows native)   │ WhisperX (batch)  │ @agent          │
│ LLM   →  │                     │ Pyannote (diarize)│ @pipeline       │
│ TTS   →  │                     │ Ollama (summarize)│ @on_message     │
│ Speaker  │                     │ Markdown export   │ @requires_vram  │
├──────────┴─────────────────────┴───────────────────┴─────────────────┤
│                        Shared Engines                                │
│  faster-whisper (STT) │ Chatterbox (TTS) │ Ollama (LLM) │ SileroVAD │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Decorators

The decorator framework lets you wire up voice infrastructure declaratively. No manual plumbing — register handlers and agents, the orchestrator does the rest.

### `@voice_command` — Human to Computer

Register a function that triggers when a phrase is detected in speech:

```python
from src.shared.decorators import voice_command

@voice_command("what time is it")
def tell_time(text):
    from datetime import datetime
    return datetime.now().strftime("%I:%M %p")

@voice_command("summarize meeting")
def summarize(text):
    # 'text' is the full spoken sentence
    return llm.generate(f"Summarize: {text}")

@voice_command("open browser")
def open_browser(text):
    import subprocess
    subprocess.Popen(["xdg-open", "https://google.com"])
    return "Opening browser."
```

### `@agent` — Define voice agents

Create agents that can talk to humans and to each other:

```python
from src.shared.decorators import agent, on_message

@agent(name="cortex", wake_word="hey cortex", role="assistant")
class CortexAgent:
    """Primary voice assistant — talks to the user."""

    def respond(self, text):
        return llm.generate(text)

    @on_message(from_agent="scribe")
    def receive_summary(self, message):
        tts.speak(f"Meeting summary ready: {message}")


@agent(name="scribe", role="transcriber")
class ScribeAgent:
    """Background agent — processes meetings, reports to cortex."""

    @on_message(from_agent="cortex")
    def handle_request(self, message):
        if "transcribe" in message:
            return batch_processor.process(message)

    @on_message(from_agent="*")  # Wildcard: listens to ALL agents
    def log_everything(self, message):
        with open("agent_log.txt", "a") as f:
            f.write(f"{message}\n")
```

### `@pipeline` — Define processing flows

Register named pipelines for each mode:

```python
from src.shared.decorators import pipeline

@pipeline(mode="conversation")
def conversation_flow(text):
    response = llm.generate(text, system="You are CORTEX.")
    tts.speak(response)
    return response

@pipeline(mode="dictation")
def dictation_flow(text):
    cleaned = llm.clean_dictation(text)
    pyperclip.copy(cleaned)  # Paste to clipboard
    return cleaned

@pipeline(mode="meeting")
def meeting_flow(audio_path):
    result = whisperx.transcribe(audio_path)
    diarized = whisperx.diarize(result)
    summary = llm.summarize(diarized)
    export(summary)
    return summary
```

### `@requires_vram` — VRAM gating

Prevent OOM by gating GPU-heavy functions:

```python
from src.shared.decorators import requires_vram

@requires_vram(4000)  # Need 4GB free
def load_chatterbox():
    from chatterbox.tts import ChatterboxTTS
    return ChatterboxTTS.from_pretrained(device="cuda")

@requires_vram(2000)
def load_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("medium.en", device="cuda")
```

If VRAM is insufficient, the function returns `None` instead of crashing with OOM.

### `@ensure_service` — Auto-start dependencies

Automatically start services before they're needed:

```python
from src.shared.decorators import ensure_service

def check_ollama():
    import httpx
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=2)
        return True
    except:
        return False

def start_ollama():
    import subprocess
    subprocess.Popen(["ollama", "serve"])

@ensure_service("ollama", check=check_ollama, start=start_ollama)
def query_llm(prompt):
    return llm.generate(prompt)
```

### `@with_fallback` — Graceful degradation

Provide fallback behavior when hardware isn't available:

```python
from src.shared.decorators import with_fallback

@with_fallback(lambda text: print(f"[no TTS] {text}"))
def speak(text):
    tts_model.generate(text)  # Fails if no GPU

@with_fallback(lambda path: "Transcription unavailable.", on_none=True)
def transcribe(path):
    return stt.transcribe(path)
```

### `@on_message` — Agent to Agent

Wire agents together without direct coupling:

```python
from src.shared.decorators import Registry

# Send a message from one agent to another
reg = Registry.instance()
reg.dispatch_message(from_agent="cortex", to_agent="scribe", message="transcribe meeting.wav")

# Broadcast to ALL agents
reg.broadcast_message(from_agent="system", message="shutdown in 60s")
```

---

## Interaction Patterns

| Pattern | Decorator | Example |
|---|---|---|
| **Human → Computer** | `@voice_command("phrase")` | "What time is it" triggers `tell_time()` |
| **Computer → Human** | `@with_fallback(tts_alt)` | LLM response spoken via TTS, falls back to text |
| **Agent → Human** | `@agent(wake_word="hey X")` | Agent speaks to user via TTS on wake word |
| **Human → Agent** | `@agent` + `respond()` | User speech routed to agent's respond method |
| **Agent → Agent** | `@on_message(from_agent="X")` | Scribe receives transcription request from Cortex |
| **Broadcast** | `Registry.broadcast_message()` | System alert sent to all registered agents |

---

## Project Structure

```
voice-stack/
├── src/
│   ├── cli.py                  # cortex CLI entry point
│   ├── orchestrator.py         # Unified service controller
│   ├── shared/
│   │   ├── protocols.py        # SOLID interfaces (STT, TTS, LLM, Exporter)
│   │   ├── config.py           # Typed config (dataclasses, layered YAML)
│   │   ├── decorators.py       # @voice_command, @agent, @pipeline, etc.
│   │   ├── model_manager.py    # Model cache + VRAM registry
│   │   └── vram_monitor.py     # GPU memory tracking
│   ├── conversation/
│   │   ├── voice_loop.py       # Layer 1: STT → LLM → TTS loop (DI)
│   │   ├── wake_word.py        # OpenWakeWord integration
│   │   └── llm_bridge.py       # Ollama client (blocking + streaming)
│   └── meetings/
│       ├── batch_process.py    # Layer 3: WhisperX pipeline (DI)
│       ├── live_capture.py     # Meetily file watcher
│       ├── summarize.py        # Meeting summarizer (DI)
│       └── export.py           # Markdown/Obsidian export
├── tests/                      # 177 tests (all pass without GPU/mic)
├── config/
│   ├── default.yaml            # Default configuration
│   └── custom-vocabulary.txt   # Domain terms (CORTEX, BRPS, etc.)
├── scripts/
│   ├── download-models.sh      # One-time model download (~4GB)
│   ├── train-wake-word.sh      # Train custom "Hey CORTEX" wake word
│   └── benchmark.sh            # Latency/VRAM benchmark
├── install.sh                  # Full WSL2+CUDA installer
└── pyproject.toml              # Package config + cortex entry point
```

---

## Configuration

Config loads in layers: `config/default.yaml` → `~/.voice-stack/config.yaml` → `--config path`.
Edit `~/.voice-stack/config.yaml` to override any setting:

```yaml
# Use a smaller model for low VRAM
stt:
  model: "small.en"

# Use a different LLM
llm:
  model: "qwen2.5:3b"

# Adjust VRAM budget for your GPU
vram:
  budget_mb: 6000   # RTX 3060 (6GB)

# Custom wake word
wake_word:
  custom_model_path: "~/.cache/voice-stack/models/wake-words/hey_cortex.onnx"

# Meeting export to Obsidian vault
meetings:
  export:
    output_dir: "~/Documents/Obsidian/Meetings"
```

---

## Custom Wake Word

Train a custom "Hey CORTEX" wake word in 3 steps:

```bash
# 1. Record 50 positive samples (say "Hey CORTEX")
./scripts/train-wake-word.sh record

# 2. Record 50 negative samples (random speech)
./scripts/train-wake-word.sh record-negative

# 3. Train the model
./scripts/train-wake-word.sh train

# Test it
./scripts/train-wake-word.sh test
```

The trained model is saved to `~/.cache/voice-stack/models/wake-words/hey_cortex.onnx` and auto-detected by the config.

---

## VRAM Budget

The stack is designed for 8GB VRAM (RTX 4060 Laptop). Peak usage by mode:

| Mode | Components | VRAM |
|---|---|---|
| Conversation | STT (2GB) + TTS (4GB) | ~6GB |
| Meeting batch | WhisperX (2GB) + Pyannote (1GB) | ~3GB |
| Meeting watch | Same as batch, on-demand | ~3GB |

The orchestrator checks VRAM before starting a mode and will warn you if there's not enough headroom. Use `@requires_vram(mb)` in your own code to gate GPU-heavy operations.

---

## Testing

All 177 tests run without GPU, microphone, or Ollama — fully mocked:

```bash
python -m pytest tests/ -v          # Full suite
python -m pytest tests/ -v -x       # Stop on first failure
python -m pytest tests/test_decorators.py -v  # Just decorators
```

---

## SOLID Principles

| Principle | Where |
|---|---|
| **Single Responsibility** | Each module does one thing: `config.py` loads config, `export.py` writes files, `decorators.py` registers handlers |
| **Open/Closed** | Swap any engine via protocols — `VoiceLoop` works with any `STTEngine`, `TTSEngine`, or `LLMEngine` |
| **Liskov Substitution** | All protocol implementations verified substitutable via `test_protocols.py` |
| **Interface Segregation** | `STTEngine`, `TTSEngine`, `LLMEngine` are narrow, focused interfaces |
| **Dependency Inversion** | `VoiceLoop`, `BatchProcessor`, `MeetingSummarizer` receive dependencies via constructor injection |

---

## Environment Variables

| Variable | Required | Purpose |
|---|---|---|
| `HF_TOKEN` | For diarization | HuggingFace token for Pyannote speaker ID |

Set it once:
```bash
echo 'export HF_TOKEN=hf_your_token_here' >> ~/.bashrc
source ~/.bashrc
```
