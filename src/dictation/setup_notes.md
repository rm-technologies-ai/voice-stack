# Layer 2: Dictation — OpenWhispr Setup

OpenWhispr is a standalone Electron app that runs Windows-native.
It is NOT part of this Python codebase.

## Installation
1. Download from OpenWhispr releases
2. Run the Windows installer
3. Configure hotkey (default: backtick)
4. Point to Ollama endpoint for LLM cleanup

## Integration with voice-stack
- Uses the same Ollama instance for text cleanup
- Custom vocabulary terms are shared via config
