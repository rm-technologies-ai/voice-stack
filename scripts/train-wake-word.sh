#!/usr/bin/env bash
set -euo pipefail

# Train a custom "Hey CORTEX" wake word for OpenWakeWord.
#
# Requirements:
# - ~50 positive samples (you saying "Hey CORTEX")
# - ~50 negative samples (random speech that is NOT the wake word)
# - openwakeword installed in venv
#
# Steps:
#   1. Record samples:  ./scripts/train-wake-word.sh record
#   2. Train model:     ./scripts/train-wake-word.sh train
#   3. Test model:      ./scripts/train-wake-word.sh test

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/../.venv"
DATA_DIR="$HOME/.voice-stack/wake-word-data"
MODEL_DIR="$HOME/.cache/voice-stack/models/wake-words"

POSITIVE_DIR="$DATA_DIR/positive"
NEGATIVE_DIR="$DATA_DIR/negative"
OUTPUT_MODEL="$MODEL_DIR/hey_cortex.onnx"

source "$VENV/bin/activate"

mkdir -p "$POSITIVE_DIR" "$NEGATIVE_DIR" "$MODEL_DIR"

case "${1:-help}" in
    record)
        echo "═══ Wake Word Sample Recording ═══"
        echo ""
        echo "Recording positive samples (say 'Hey CORTEX' after each beep)."
        echo "Press Ctrl+C when done."
        echo ""
        echo "Samples will be saved to: $POSITIVE_DIR"
        echo ""

        COUNT=0
        while true; do
            COUNT=$((COUNT + 1))
            FILENAME="$POSITIVE_DIR/hey_cortex_$(printf '%03d' $COUNT).wav"
            echo "  [$COUNT] Recording... (say 'Hey CORTEX', then wait 1s)"

            python3 -c "
import sounddevice as sd
import soundfile as sf
import numpy as np

audio = sd.rec(int(2 * 16000), samplerate=16000, channels=1, dtype='int16')
sd.wait()
sf.write('$FILENAME', audio, 16000)
print('    Saved: $FILENAME')
"
            echo ""

            if [ "$COUNT" -ge 50 ]; then
                echo "Collected $COUNT samples. Run './scripts/train-wake-word.sh train' next."
                break
            fi

            read -t 1 -p "  Press Enter for next (or Ctrl+C to stop)..." || true
        done
        ;;

    record-negative)
        echo "═══ Negative Sample Recording ═══"
        echo ""
        echo "Recording negative samples (say random things that are NOT 'Hey CORTEX')."
        echo ""

        COUNT=0
        while true; do
            COUNT=$((COUNT + 1))
            FILENAME="$NEGATIVE_DIR/negative_$(printf '%03d' $COUNT).wav"
            echo "  [$COUNT] Recording..."

            python3 -c "
import sounddevice as sd
import soundfile as sf

audio = sd.rec(int(2 * 16000), samplerate=16000, channels=1, dtype='int16')
sd.wait()
sf.write('$FILENAME', audio, 16000)
print('    Saved: $FILENAME')
"
            echo ""

            if [ "$COUNT" -ge 50 ]; then
                echo "Collected $COUNT negative samples."
                break
            fi

            read -t 1 -p "  Press Enter for next (or Ctrl+C to stop)..." || true
        done
        ;;

    train)
        echo "═══ Training Wake Word Model ═══"
        echo ""

        POS_COUNT=$(find "$POSITIVE_DIR" -name "*.wav" | wc -l)
        NEG_COUNT=$(find "$NEGATIVE_DIR" -name "*.wav" | wc -l)

        echo "Positive samples: $POS_COUNT"
        echo "Negative samples: $NEG_COUNT"

        if [ "$POS_COUNT" -lt 10 ]; then
            echo "Error: Need at least 10 positive samples. Run: $0 record"
            exit 1
        fi

        echo ""
        echo "Training with OpenWakeWord..."

        python3 -c "
from openwakeword.train import train_model

pos_dir = '$POSITIVE_DIR'
neg_dir = '$NEGATIVE_DIR'
output = '$OUTPUT_MODEL'

print('Training model...')
print('Positive dir:', pos_dir)
print('Negative dir:', neg_dir)
print('Output:', output)

try:
    train_model(
        positive_audio_dir=pos_dir,
        negative_audio_dir=neg_dir,
        output_path=output,
        model_name='hey_cortex',
    )
    print(f'Model saved to: {output}')
except (ImportError, AttributeError) as e:
    print(f'Training API not directly available: {e}')
    print('Use the Colab notebook or manual training pipeline instead.')
    print('See: https://github.com/dscripka/openWakeWord#training-new-models')
"
        ;;

    test)
        echo "═══ Testing Wake Word Model ═══"
        echo ""

        if [ ! -f "$OUTPUT_MODEL" ]; then
            echo "No trained model found at: $OUTPUT_MODEL"
            echo "Testing with built-in 'hey_jarvis' model instead..."
            MODEL_ARG=""
        else
            echo "Testing model: $OUTPUT_MODEL"
            MODEL_ARG="$OUTPUT_MODEL"
        fi

        python3 -c "
import sounddevice as sd
import numpy as np
import openwakeword
from openwakeword.model import Model

openwakeword.utils.download_models()

model_path = '$MODEL_ARG' if '$MODEL_ARG' else None
oww = Model(
    wakeword_models=[model_path] if model_path else ['hey_jarvis'],
    inference_framework='onnx',
)

print('Listening... Say the wake word (Ctrl+C to stop)')
print()

stream = sd.InputStream(samplerate=16000, channels=1, dtype='int16', blocksize=1280)
stream.start()

try:
    while True:
        chunk, _ = stream.read(1280)
        audio = np.frombuffer(chunk, dtype=np.int16)
        predictions = oww.predict(audio)
        for name, score in predictions.items():
            if score > 0.5:
                print(f'  WAKE DETECTED: {name} (score: {score:.3f})')
                oww.reset()
except KeyboardInterrupt:
    pass
finally:
    stream.stop()
    stream.close()
    print('Done.')
"
        ;;

    *)
        echo "Usage: $0 {record|record-negative|train|test}"
        echo ""
        echo "  record           Record ~50 positive samples ('Hey CORTEX')"
        echo "  record-negative  Record ~50 negative samples (non-wake speech)"
        echo "  train            Train custom wake word model"
        echo "  test             Test wake word detection (live mic)"
        ;;
esac
