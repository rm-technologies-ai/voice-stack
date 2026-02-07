"""Tests for SOLID protocol compliance (TDD)."""

from src.shared.protocols import (
    STTEngine,
    TTSEngine,
    LLMEngine,
    WakeWordEngine,
    Exporter,
    Summarizer,
    TranscriptionResult,
    TranscriptionSegment,
)


class TestTranscriptionResult:
    def test_text_property_joins_segments(self):
        result = TranscriptionResult(
            segments=[
                TranscriptionSegment(text="Hello"),
                TranscriptionSegment(text="world"),
            ]
        )
        assert result.text == "Hello world"

    def test_empty_segments(self):
        result = TranscriptionResult(segments=[])
        assert result.text == ""

    def test_segment_is_frozen(self):
        seg = TranscriptionSegment(text="hello", start=0.0, end=1.0)
        try:
            seg.text = "changed"
            assert False, "Should be frozen"
        except AttributeError:
            pass

    def test_result_is_frozen(self):
        result = TranscriptionResult(segments=[])
        try:
            result.language = "fr"
            assert False, "Should be frozen"
        except AttributeError:
            pass


class TestProtocolCompliance:
    """Verify that concrete implementations satisfy protocol interfaces."""

    def test_mock_stt_satisfies_protocol(self):
        class MockSTT:
            def transcribe(self, audio_path: str) -> TranscriptionResult:
                return TranscriptionResult(segments=[])

            def transcribe_realtime(self) -> str:
                return ""

        assert isinstance(MockSTT(), STTEngine)

    def test_mock_tts_satisfies_protocol(self):
        class MockTTS:
            def speak(self, text: str) -> None:
                pass

        assert isinstance(MockTTS(), TTSEngine)

    def test_mock_llm_satisfies_protocol(self):
        class MockLLM:
            def generate(self, prompt: str, system: str = "") -> str:
                return ""

            def stream(self, prompt, system=""):
                yield ""

            def is_available(self) -> bool:
                return True

        assert isinstance(MockLLM(), LLMEngine)

    def test_mock_exporter_satisfies_protocol(self):
        class MockExporter:
            def export(self, transcript, summary, source_file, **kwargs):
                return "/tmp/test.md"

        assert isinstance(MockExporter(), Exporter)

    def test_mock_summarizer_satisfies_protocol(self):
        class MockSummarizer:
            def summarize(self, transcript):
                return ""

            def extract_action_items(self, transcript):
                return ""

        assert isinstance(MockSummarizer(), Summarizer)

    def test_non_conforming_class_fails(self):
        class NotAnSTT:
            def some_other_method(self):
                pass

        assert not isinstance(NotAnSTT(), STTEngine)
