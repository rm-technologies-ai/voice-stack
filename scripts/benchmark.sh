#!/usr/bin/env bash
set -euo pipefail

# Benchmark latency and VRAM for voice-stack components.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/../.venv"

source "$VENV/bin/activate"

echo "═══ voice-stack Benchmark ═══"
echo ""

python3 -c "
import time
import sys

# VRAM baseline
print('--- VRAM Baseline ---')
try:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total = (getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)) / 1024**3
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'Total VRAM: {total:.1f}GB')
        print(f'Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.0f}MB')
    else:
        print('No CUDA GPU available')
        sys.exit(1)
except ImportError:
    print('PyTorch not installed')
    sys.exit(1)

# STT benchmark
print()
print('--- STT Benchmark (tiny.en) ---')
from faster_whisper import WhisperModel
import numpy as np
import soundfile as sf
import tempfile

t0 = time.time()
stt = WhisperModel('tiny.en', device='cuda', compute_type='float16')
load_time = time.time() - t0
print(f'Model load: {load_time:.2f}s')
print(f'VRAM after STT: {torch.cuda.memory_allocated(0) / 1024**2:.0f}MB')

# Generate 5s test audio
tone = (np.sin(2 * np.pi * 440 * np.arange(5 * 16000) / 16000) * 0.3).astype(np.float32)
with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
    sf.write(f.name, tone, 16000)
    t0 = time.time()
    segments, info = stt.transcribe(f.name)
    list(segments)  # consume generator
    transcribe_time = time.time() - t0
print(f'Transcribe 5s audio: {transcribe_time:.2f}s ({5/transcribe_time:.1f}x realtime)')

del stt
torch.cuda.empty_cache()

# LLM benchmark
print()
print('--- LLM Benchmark (Ollama) ---')
import httpx
try:
    t0 = time.time()
    resp = httpx.post(
        'http://localhost:11434/api/generate',
        json={'model': 'llama3.2:3b', 'prompt': 'Say hello in one word.', 'stream': False},
        timeout=30,
    )
    llm_time = time.time() - t0
    if resp.status_code == 200:
        print(f'Response: {resp.json()[\"response\"][:50]}')
        print(f'Latency: {llm_time:.2f}s')
    else:
        print(f'Error: HTTP {resp.status_code}')
except Exception as e:
    print(f'Ollama not available: {e}')

print()
print('--- Final VRAM ---')
print(f'Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.0f}MB')
print(f'Reserved: {torch.cuda.memory_reserved(0) / 1024**2:.0f}MB')
"
