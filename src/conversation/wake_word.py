"""
OpenWakeWord integration for always-on wake word detection.

Implements WakeWordEngine protocol (DIP).
Supports built-in models and custom-trained wake words.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.shared.config import VoiceStackConfig


class WakeWordDetector:
    """Continuously listens for a wake word using OpenWakeWord."""

    def __init__(self, config: VoiceStackConfig):
        self.config = config
        self.model_name = config.wake_word.model
        self.threshold = config.wake_word.threshold
        self.custom_model_path = config.wake_word.custom_model_path
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._oww_model = None

    def _load_model(self):
        """Load OpenWakeWord model."""
        import openwakeword
        from openwakeword.model import Model

        openwakeword.utils.download_models()

        model_paths = []
        if self.custom_model_path and Path(self.custom_model_path).exists():
            model_paths.append(self.custom_model_path)

        self._oww_model = Model(
            wakeword_models=model_paths if model_paths else [self.model_name],
            inference_framework="onnx",
        )

    def start(self, on_wake: Callable[[], None], chunk_size: int = 1280):
        """
        Start listening for wake word in background thread.

        Args:
            on_wake: Callback fired when wake word detected.
            chunk_size: Audio chunk size (1280 = 80ms at 16kHz).
        """
        if self._running:
            return

        self._load_model()
        self._running = True

        def _listen():
            import sounddevice as sd

            stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="int16",
                blocksize=chunk_size,
            )
            stream.start()

            while self._running:
                audio_chunk, _ = stream.read(chunk_size)
                audio_np = np.frombuffer(audio_chunk, dtype=np.int16)

                predictions = self._oww_model.predict(audio_np)

                for model_name, score in predictions.items():
                    if score >= self.threshold:
                        self._oww_model.reset()
                        on_wake()
                        time.sleep(0.5)
                        break

            stream.stop()
            stream.close()

        self._thread = threading.Thread(target=_listen, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop listening."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stop()
