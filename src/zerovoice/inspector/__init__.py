"""Voice Quality Inspector: compare generated speech (via ASR transcript) with the source script.

Scope (important): this measures TRANSCRIPTION AGREEMENT only, i.e. whether an ASR model heard the intended
words. It does not measure pronunciation quality, accent, prosody or speaker similarity; a word can be
transcribed correctly yet sound accented or mispronounced, and ASR errors can flag correct speech.

Modules (pure Python unless noted, so any env/UI can import them):
  textnorm   normalisation used identically on script and transcript
  align      word alignment, WER, error classification (missing/substituted/unexpected/repeated)
  report     sentence-level report with timestamps (JSON + Markdown)
  takes      per-sentence take store, manual approval, bounded regeneration planning
  transcribe Faster Whisper wrapper (whisper env only)
"""
