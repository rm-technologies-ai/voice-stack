#!/usr/bin/env bash
set -euo pipefail

# voice-stack installer for WSL2 Ubuntu + CUDA
# Prerequisites: CUDA toolkit installed, Ollama running

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
CONFIG_DIR="$HOME/.voice-stack"
MODEL_DIR="$HOME/.cache/voice-stack/models"
LOG_DIR="$CONFIG_DIR/logs"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log() { echo -e "${GREEN}[voice-stack]${NC} $1"; }
warn() { echo -e "${YELLOW}[voice-stack]${NC} $1"; }
err() { echo -e "${RED}[voice-stack]${NC} $1" >&2; }

# ─── Preflight ────────────────────────────────────────────────────────────────

log "Preflight checks..."

# Python
if ! command -v python3.11 &>/dev/null && ! command -v python3 &>/dev/null; then
    err "Python 3.11+ required. Install: sudo apt install python3.11 python3.11-venv"
    exit 1
fi
PYTHON=$(command -v python3.11 || command -v python3)
PY_VERSION=$($PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
log "Python: $PY_VERSION"

# CUDA
if ! command -v nvidia-smi &>/dev/null; then
    err "nvidia-smi not found. CUDA driver required in WSL2."
    exit 1
fi
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
log "GPU: ${GPU_MEM}MB detected"

# Ollama
if ! command -v ollama &>/dev/null; then
    warn "Ollama not found. Install: curl -fsSL https://ollama.com/install.sh | sh"
    warn "Continuing without LLM backend..."
fi

# ─── Directories ──────────────────────────────────────────────────────────────

mkdir -p "$CONFIG_DIR" "$MODEL_DIR" "$LOG_DIR"

# ─── Virtual Environment ─────────────────────────────────────────────────────

log "Creating virtual environment..."
$PYTHON -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel setuptools

# ─── Core Dependencies ───────────────────────────────────────────────────────

log "Installing core dependencies..."

# STT: faster-whisper (CTranslate2 + CUDA)
pip install faster-whisper

# VAD: silero
pip install silero-vad

# RealtimeSTT + RealtimeTTS (Layer 1: Conversation)
pip install RealtimeSTT RealtimeTTS

# OpenWakeWord (wake word detection)
pip install openwakeword

# TTS: Chatterbox-Turbo
pip install chatterbox-tts

# Meeting transcription (Layer 3)
pip install whisperx

# Pyannote (speaker diarization) - requires HuggingFace token
pip install pyannote.audio

# LLM client
pip install ollama httpx

# Utilities
pip install pyyaml sounddevice numpy torch torchaudio
pip install rich  # CLI formatting

# Dev dependencies
pip install pytest pytest-cov

# ─── Default Config ──────────────────────────────────────────────────────────

if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
    log "Writing default config..."
    cp "$SCRIPT_DIR/config/default.yaml" "$CONFIG_DIR/config.yaml"
fi

if [ ! -f "$CONFIG_DIR/custom-vocabulary.txt" ]; then
    cp "$SCRIPT_DIR/config/custom-vocabulary.txt" "$CONFIG_DIR/custom-vocabulary.txt"
fi

# ─── Verify ──────────────────────────────────────────────────────────────────

log "Verifying installation..."

$PYTHON -c "
import faster_whisper; print('  ✓ faster-whisper')
import RealtimeSTT; print('  ✓ RealtimeSTT')
import RealtimeTTS; print('  ✓ RealtimeTTS')
import openwakeword; print('  ✓ openwakeword')
import torch; print(f'  ✓ torch (CUDA: {torch.cuda.is_available()})')
print()
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f}GB')
"

log "Installation complete."
log ""
log "Next steps:"
log "  1. Download models:  ./scripts/download-models.sh"
log "  2. Set HuggingFace token for Pyannote (speaker diarization):"
log "     export HF_TOKEN=your_token_here"
log "     (Accept license at https://huggingface.co/pyannote/speaker-diarization-3.1)"
log "  3. Start conversation:  python -m src.conversation.voice_loop"
log "  4. Install OpenWhispr for dictation:  See install-windows.ps1"
