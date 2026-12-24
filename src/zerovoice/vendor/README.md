# Vendored third-party code

## openvoice/ — OpenVoice V2 tone-colour converter
- Source: https://github.com/myshell-ai/OpenVoice @ `74a1d147b17a8c3092dd5430504bd83ef6c7eb23` (2025-04-19). MIT licence (`openvoice/LICENSE`).
- Copied verbatim except import paths: `attentions.py`, `commons.py`, `models.py`, `modules.py`, `transforms.py`, `utils.py`.
- `mel_processing.py`: reduced to `spectrogram_torch` with `return_complex=True` (same math).
- Not included: text frontend, base-speaker TTS, Whisper-based segmentation (`se_extractor`), Gradio app.
- Reason: the official package pins numpy 1.22 / librosa 0.9.1 / gradio 3.48 / faster-whisper (not installable on Python 3.12, and pulls Whisper).
- Wrapper with Zero Voice conventions: `src/zerovoice/engines/openvoice_converter.py`.
- Weights: `myshell-ai/OpenVoiceV2` `converter/` (MIT), local only. Watermark: WavMark (`wavmark==0.0.3`, MIT; weights `M4869/WavMark`, MIT) loaded locally with `weights_only=True`.
