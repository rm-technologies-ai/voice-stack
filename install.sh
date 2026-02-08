#!/usr/bin/env bash
set -euo pipefail

# voice-stack installer for WSL2 Ubuntu + CUDA
# Prerequisites: CUDA toolkit installed

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
CONFIG_DIR="$HOME/.voice-stack"
MODEL_DIR="$HOME/.cache/voice-stack/models"
LOG_DIR="$CONFIG_DIR/logs"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log()  { echo -e "${GREEN}[voice-stack]${NC} $1"; }
warn() { echo -e "${YELLOW}[voice-stack]${NC} $1"; }
err()  { echo -e "${RED}[voice-stack]${NC} $1" >&2; }
info() { echo -e "${BLUE}[voice-stack]${NC} $1"; }

FAILED_PACKAGES=()

# pip_install: install with error capture — does not abort on failure
pip_install() {
    local label="$1"
    shift
    info "Installing $label..."
    if pip install "$@" 2>&1 | tail -1; then
        log "  ✓ $label"
    else
        warn "  ✗ $label failed (continuing)"
        FAILED_PACKAGES+=("$label")
    fi
}

# ─── Preflight ────────────────────────────────────────────────────────────────

log "Preflight checks..."

# Python
if ! command -v python3.11 &>/dev/null && ! command -v python3 &>/dev/null; then
    err "Python 3.11+ required. Install: sudo apt install python3.11 python3.11-venv"
    exit 1
fi
PYTHON=$(command -v python3.11 || command -v python3)
PY_VERSION=$($PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MINOR=$($PYTHON -c 'import sys; print(sys.version_info.minor)')
if [ "$PY_MINOR" -lt 11 ]; then
    err "Python 3.11+ required (found $PY_VERSION)"
    exit 1
fi
log "Python: $PY_VERSION"

# CUDA
if ! command -v nvidia-smi &>/dev/null; then
    err "nvidia-smi not found. CUDA driver required in WSL2."
    exit 1
fi
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
log "GPU: $GPU_NAME (${GPU_MEM}MB)"

# Ollama
if command -v ollama &>/dev/null; then
    log "Ollama: found"
else
    warn "Ollama not found. Install: curl -fsSL https://ollama.com/install.sh | sh"
    warn "Continuing without LLM backend..."
fi

# ─── System Dependencies ─────────────────────────────────────────────────────

log "Installing system dependencies (requires sudo)..."

SYSTEM_PKGS=(
    portaudio19-dev    # PyAudio (RealtimeSTT microphone input)
    libsndfile1-dev    # soundfile (audio I/O)
    libasound2-dev     # ALSA (Linux audio)
    ffmpeg             # Audio/video codec support (whisperx, av)
    espeak-ng          # pyttsx3 fallback TTS engine
    libespeak-ng-dev   # espeak development headers
)

# Check which packages are already installed
MISSING_PKGS=()
for pkg in "${SYSTEM_PKGS[@]}"; do
    if ! dpkg -s "$pkg" &>/dev/null; then
        MISSING_PKGS+=("$pkg")
    fi
done

if [ ${#MISSING_PKGS[@]} -eq 0 ]; then
    log "All system packages already installed"
else
    info "Need to install: ${MISSING_PKGS[*]}"
    # Try sudo — if it fails (no tty, no password), advise user and continue
    if sudo -n true 2>/dev/null; then
        sudo apt-get update -qq && sudo apt-get install -y -qq "${MISSING_PKGS[@]}"
        log "System packages installed"
    else
        warn "Cannot run sudo non-interactively."
        warn "Please run this command in a terminal, then re-run ./install.sh:"
        warn ""
        warn "  sudo apt-get install -y ${MISSING_PKGS[*]}"
        warn ""
        warn "Continuing anyway — some pip packages may fail to build."
    fi
fi

# ─── Directories ──────────────────────────────────────────────────────────────

mkdir -p "$CONFIG_DIR" "$MODEL_DIR" "$LOG_DIR"

# ─── Virtual Environment ─────────────────────────────────────────────────────

if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
    log "Using existing virtual environment"
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip wheel setuptools -q
else
    log "Creating virtual environment..."
    $PYTHON -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip wheel setuptools
fi

# ─── Core Dependencies (grouped by layer) ────────────────────────────────────

log ""
log "═══ Installing Python dependencies ═══"
log ""

# --- Shared engines (needed by all layers) ---

pip_install "torch + torchaudio (CUDA)" \
    torch torchaudio --index-url https://download.pytorch.org/whl/cu126

pip_install "faster-whisper (STT)" \
    faster-whisper

pip_install "silero-vad (voice activity detection)" \
    silero-vad

pip_install "httpx + ollama (LLM client)" \
    httpx ollama

pip_install "pyyaml + numpy + sounddevice" \
    pyyaml numpy sounddevice

pip_install "rich (CLI formatting)" \
    rich

# --- Layer 1: Conversation ---

pip_install "PyAudio (microphone input)" \
    PyAudio

pip_install "RealtimeSTT (streaming speech-to-text)" \
    RealtimeSTT

pip_install "elevenlabs (TTS API, pinned for RealtimeTTS compat)" \
    "elevenlabs>=0.2.24,<1.0"

pip_install "RealtimeTTS (streaming text-to-speech)" \
    RealtimeTTS

pip_install "openwakeword (wake word detection)" \
    openwakeword

# chatterbox-tts pins old numpy/torch — install without deps, then add missing ones
pip_install "chatterbox-tts (Chatterbox-Turbo TTS, no-deps)" \
    chatterbox-tts --no-deps

pip_install "chatterbox deps (conformer, diffusers, librosa, etc.)" \
    conformer diffusers librosa pykakasi pyloudnorm resemble-perth \
    s3tokenizer spacy-pkuseg

# --- Layer 3: Meeting transcription ---

pip_install "whisperx (batch transcription + alignment)" \
    whisperx

pip_install "pyannote.audio (speaker diarization)" \
    pyannote.audio

# --- Dev tools ---

pip_install "pytest (test framework)" \
    pytest pytest-cov

# ─── Default Config ──────────────────────────────────────────────────────────

if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
    log "Writing default config..."
    cp "$SCRIPT_DIR/config/default.yaml" "$CONFIG_DIR/config.yaml"
fi

if [ ! -f "$CONFIG_DIR/custom-vocabulary.txt" ]; then
    cp "$SCRIPT_DIR/config/custom-vocabulary.txt" "$CONFIG_DIR/custom-vocabulary.txt"
fi

# ─── Verify ──────────────────────────────────────────────────────────────────

log ""
log "═══ Verifying installation ═══"
log ""

python -c "
results = []
def check(name, import_stmt):
    try:
        exec(import_stmt)
        results.append(('✓', name))
    except ImportError as e:
        results.append(('✗', f'{name} ({e})'))

check('faster-whisper',  'import faster_whisper')
check('silero-vad',      'import silero_vad')
check('torch',           'import torch')
check('RealtimeSTT',     'import RealtimeSTT')
check('RealtimeTTS',     'import RealtimeTTS')
check('openwakeword',    'import openwakeword')
check('httpx',           'import httpx')
check('sounddevice',     'import sounddevice')
check('PyAudio',         'import pyaudio')
check('pyyaml',          'import yaml')
check('rich',            'import rich')
check('numpy',           'import numpy')

for status, name in results:
    print(f'  {status} {name}')

import torch
print()
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    props = torch.cuda.get_device_properties(0)
    vram = (getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)) / 1024**3
    print(f'  VRAM: {vram:.1f}GB')

failed = [name for status, name in results if status == '✗']
if failed:
    print()
    print(f'  WARNING: {len(failed)} package(s) failed to import')
"

# ─── Summary ─────────────────────────────────────────────────────────────────

log ""
if [ ${#FAILED_PACKAGES[@]} -gt 0 ]; then
    warn "═══ Installation completed with warnings ═══"
    warn ""
    warn "The following packages failed to install:"
    for pkg in "${FAILED_PACKAGES[@]}"; do
        warn "  ✗ $pkg"
    done
    warn ""
    warn "These are likely optional — core functionality may still work."
    warn "Re-run ./install.sh to retry, or install manually with pip."
else
    log "═══ Installation complete ═══"
fi

log ""
log "Next steps:"
log "  1. Start the stack:       python -m src.cli up"
log "  2. Start conversation:    python -m src.cli conversation"
log "  3. Process a meeting:     python -m src.cli meeting process /path/to/audio.wav"
log ""
log "Optional:"
log "  - Download models:        ./scripts/download-models.sh"
log "  - Train wake word:        ./scripts/train-wake-word.sh record"
log "  - Set HF token:           export HF_TOKEN=your_token_here"
log "    (Needed for speaker diarization — accept license at"
log "     https://huggingface.co/pyannote/speaker-diarization-3.1)"
