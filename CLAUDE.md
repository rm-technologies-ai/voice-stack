# VOICE-STACK — CORTEX Voice Intelligence Layer

## Project Purpose
Local-first voice intelligence stack for Windows 11 Pro + WSL2 Ubuntu on RTX 4060 Laptop (8GB VRAM).
Three capabilities: hands-free voice conversation, system-wide dictation, and meeting transcription.

## Hardware Constraints
- GPU: NVIDIA RTX 4060 Laptop (8GB VRAM, Ada Lovelace) — CUDA 13.0
- CPU: Intel i7-13650HX (20 threads)
- RAM: 32GB DDR5
- OS: Windows 11 Pro host, WSL2 Ubuntu dev environment
- Concurrent budget: STT + TTS must share 8GB VRAM ceiling

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    VOICE-STACK                          │
├──────────────┬──────────────────┬───────────────────────┤
│  LAYER 1     │  LAYER 2         │  LAYER 3              │
│  Conversation│  Dictation       │  Meeting Intel         │
│              │                  │                        │
│  RealtimeSTT │  OpenWhispr      │  Meetily (live)        │
│  + TTS       │  (system-wide    │  WhisperX (post)       │
│  + VoiceChat │   voice typing)  │  Pyannote (diarize)    │
│              │                  │                        │
│  Wake → STT  │  PTT → STT      │  Capture → STT         │
│  → LLM → TTS│  → LLM cleanup   │  → Diarize → Summarize │
│  → Speaker   │  → Paste         │  → Export              │
└──────┬───────┴────────┬─────────┴───────────┬───────────┘
       │                │                     │
       └────────────────┴─────────────────────┘
                        │
              ┌─────────▼──────────┐
              │   SHARED ENGINES   │
              │                    │
              │  faster-whisper    │  ← STT (all layers)
              │  SileroVAD         │  ← Voice Activity Detection
              │  Chatterbox-Turbo  │  ← TTS (conversation)
              │  Ollama            │  ← LLM (cleanup + summary)
              │  Pyannote 4.0     │  ← Speaker diarization
              └────────────────────┘
```

## The Stack (Precise)

### Shared Engines (install once, used by all layers)
| Component | Package | VRAM | Purpose |
|-----------|---------|------|---------|
| STT | `faster-whisper` (medium.en) | ~2GB | All transcription |
| VAD | `silero-vad` | CPU | Voice activity detection |
| TTS | `chatterbox-turbo` (350M) | ~4GB | Voice output |
| LLM | Ollama (llama3.2:3b or qwen2.5:3b) | CPU/separate | Cleanup + summarization |
| Diarization | `pyannote.audio` 4.0 (community-1) | ~1GB | Speaker identification |

**Peak concurrent VRAM: ~6-7GB** (STT + TTS, diarization runs post-meeting)

### Layer 1: Conversation (hands-free voice loop)
| Component | Package |
|-----------|---------|
| Pipeline | `RealtimeSTT` + `RealtimeTTS` + `RealtimeVoiceChat` |
| Wake word | `openwakeword` (trainable — "Hey CORTEX") |
| VAD | SileroVAD + WebRTCVAD (included in RealtimeSTT) |
| STT | faster-whisper medium.en via RealtimeSTT |
| TTS | Chatterbox-Turbo via RealtimeTTS |
| LLM | Ollama endpoint (localhost:11434) |
| Barge-in | Built-in interruption support |

### Layer 2: Dictation (system-wide voice typing)
| Component | Package |
|-----------|---------|
| App | OpenWhispr (Electron, native Windows installer) |
| STT | Whisper models or Parakeet V3 (via sherpa-onnx) |
| Post-process | LLM cleanup via Ollama (punctuation, filler removal, tone) |
| Agent mode | Voice commands vs dictation text auto-separated |
| Custom dict | CORTEX, BRPS, SoT, DAG, etc. |
| Hotkey | Configurable (default: backtick) |

### Layer 3: Meeting Transcription
| Component | Package |
|-----------|---------|
| Live capture | Meetily (system audio + mic, no bot) |
| Offline batch | WhisperX (70x real-time, word-level timestamps) |
| Diarization | Pyannote community-1 (via WhisperX integration) |
| Summarization | Ollama (action items, decisions, notes) |
| Archive | Scriberr (folder watcher, chat-with-transcript) |

## Development Rules
- Python 3.11+ (match CUDA/PyTorch compatibility)
- All audio processing in WSL2 (CUDA passthrough)
- OpenWhispr runs Windows-native (Electron)
- Meetily runs Windows-native (desktop app)
- Config files in `~/.voice-stack/`
- Logs in `~/.voice-stack/logs/`
- Models cached in `~/.cache/voice-stack/models/`
- Never upload audio to cloud unless explicitly configured with user's own API keys

## File Structure
```
voice-stack/
├── CLAUDE.md                 # This file
├── README.md                 # User-facing docs
├── install.sh                # Master installer (WSL2)
├── install-windows.ps1       # Windows-native components
├── config/
│   ├── default.yaml          # Default configuration
│   └── custom-vocabulary.txt # Domain-specific terms
├── src/
│   ├── conversation/         # Layer 1: RealtimeSTT/TTS voice loop
│   │   ├── __init__.py
│   │   ├── voice_loop.py     # Main conversation engine
│   │   ├── wake_word.py      # OpenWakeWord integration
│   │   └── llm_bridge.py     # Ollama connector
│   ├── dictation/            # Layer 2: Notes on OpenWhispr config
│   │   └── setup_notes.md    # OpenWhispr is standalone Electron app
│   ├── meetings/             # Layer 3: Meeting transcription
│   │   ├── __init__.py
│   │   ├── live_capture.py   # Meetily integration wrapper
│   │   ├── batch_process.py  # WhisperX offline pipeline
│   │   ├── summarize.py      # Ollama summarization
│   │   └── export.py         # Markdown/Obsidian export
│   └── shared/               # Shared utilities
│       ├── __init__.py
│       ├── config.py          # Typed configuration loading
│       ├── protocols.py       # Abstract interfaces (SOLID)
│       ├── model_manager.py  # Download/cache/verify models
│       └── vram_monitor.py   # GPU memory tracking
├── tests/
│   ├── test_config.py         # Config loading tests
│   ├── test_protocols.py      # Interface compliance tests
│   ├── test_vram_monitor.py   # VRAM monitor tests
│   ├── test_llm_bridge.py     # LLM bridge tests
│   ├── test_wake_word.py      # Wake word tests
│   ├── test_voice_loop.py     # Voice loop tests
│   ├── test_batch_process.py  # Batch processing tests
│   ├── test_live_capture.py   # Live capture tests
│   ├── test_summarize.py      # Summarizer tests
│   ├── test_export.py         # Export tests
│   └── test_pipeline.py      # End-to-end pipeline test
└── scripts/
    ├── download-models.sh    # Pre-download all models
    ├── train-wake-word.sh    # Train custom "Hey CORTEX" wake word
    └── benchmark.sh          # Latency/VRAM benchmark
```

## Key Commands
```bash
# Install everything
./install.sh

# Download models (one-time, ~4GB total)
./scripts/download-models.sh

# Start conversation mode
python -m src.conversation.voice_loop

# Run meeting batch processing
python -m src.meetings.batch_process /path/to/recording.wav

# Run tests
python -m pytest tests/ -v

# Benchmark latency
./scripts/benchmark.sh
```
