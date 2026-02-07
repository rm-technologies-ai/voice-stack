#!/usr/bin/env bash
set -euo pipefail

# Pre-download all models for voice-stack.
# Run once after install to avoid first-run delays.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/../.venv"

source "$VENV/bin/activate"

echo "═══ Downloading voice-stack models ═══"
echo ""

# STT: faster-whisper medium.en
echo "[1/4] Downloading faster-whisper medium.en..."
python3 -c "
from faster_whisper import WhisperModel
model = WhisperModel('medium.en', device='cpu', compute_type='int8')
print('  Downloaded: faster-whisper medium.en')
del model
"

# Wake word: OpenWakeWord default models
echo ""
echo "[2/4] Downloading OpenWakeWord models..."
python3 -c "
import openwakeword
openwakeword.utils.download_models()
print('  Downloaded: OpenWakeWord default models')
"

# VAD: Silero (downloads on first use via torch.hub)
echo ""
echo "[3/4] Downloading Silero VAD..."
python3 -c "
import torch
model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad')
print('  Downloaded: Silero VAD')
"

# Ollama model pull
echo ""
echo "[4/4] Pulling Ollama model (llama3.2:3b)..."
if command -v ollama &>/dev/null; then
    ollama pull llama3.2:3b
    echo "  Downloaded: llama3.2:3b"
else
    echo "  Skipped: Ollama not installed"
fi

echo ""
echo "═══ All models downloaded ═══"
echo ""
echo "Note: Chatterbox-Turbo and Pyannote models download on first use."
echo "Pyannote requires HF_TOKEN: export HF_TOKEN=your_token"
