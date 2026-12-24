"""Lean, sync-free replacement for Qwen3-TTS's per-frame code-predictor `generate()` call (Phase 3E).

Why: for every 12 Hz audio frame the talker calls `code_predictor.generate()` to sample 15 residual codebook tokens.
The generic Hugging Face loop around those 15 tiny forward passes adds Python set-up and a GPU->CPU synchronisation on
every step (stopping-criteria checks), which leaves the GPU idle while the CPU waits.

Exactness: this loop makes the *same* forward calls with the *same* arguments that transformers 4.57.3 makes
(verified by capturing them: cache_position, DynamicCache, input_ids / inputs_embeds, generation_steps; no attention
mask, no position_ids), applies the same logits warpers in the same order (Temperature, TopK[, TopP]) to float32
logits, and draws with `torch.multinomial` exactly once per token, so the random stream is consumed identically.
Output is verified bit-identical to the stock path on both approved presets (tests/test_presets_render.py --fast).

Anything outside the verified configuration (greedy decoding, other processors, different transformers version)
falls back to the original `generate()` unchanged.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

VERIFIED_TRANSFORMERS = "4.57.3"
_SUPPORTED_KW = {"inputs_embeds", "max_new_tokens", "do_sample", "top_p", "top_k", "temperature",
                 "output_hidden_states", "return_dict_in_generate"}


def _warpers(temperature, top_k, top_p):
    # Same conditions and order as GenerationMixin._get_logits_processor (sampling path, min_tokens_to_keep=1).
    w = []
    if temperature is not None and temperature != 1.0:
        w.append(TemperatureLogitsWarper(temperature))
    if top_k is not None and top_k != 0:
        w.append(TopKLogitsWarper(top_k=top_k, min_tokens_to_keep=1))
    if top_p is not None and top_p < 1.0:
        w.append(TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=1))
    return w


class _GraphedFrame:
    """One CUDA graph replaying a whole frame (prefill + 14 decode steps + 15 samples).

    Captured once per (shape, sampling settings); warm-up and capture run with the CUDA RNG state saved and restored,
    so seeded generation consumes the random stream exactly as the eager path does (verified bit-identical)."""

    def __init__(self, run, example_emb):
        self.static_in = example_emb.clone()
        rng = torch.cuda.get_rng_state()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run(self.static_in)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = run(self.static_in)
        torch.cuda.set_rng_state(rng)

    def __call__(self, emb):
        self.static_in.copy_(emb)
        self.graph.replay()
        return self.static_out.clone()


def install(qwen_model, cuda_graph: bool = False) -> bool:
    """Patch `qwen_model.talker.code_predictor.generate` on this instance only. Returns False if not applicable."""
    if transformers.__version__ != VERIFIED_TRANSFORMERS:
        return False
    pred = qwen_model.talker.code_predictor
    if getattr(pred, "_zv_fast", False):
        return True
    stock = pred.generate
    gen_cfg = pred.generation_config
    if gen_cfg.repetition_penalty not in (None, 1.0) or gen_cfg.eos_token_id is not None:
        return False

    graphs: dict = {}
    pred._zv_graphs = graphs

    @torch.no_grad()
    def lean_generate(**kw):
        if set(kw) - _SUPPORTED_KW or not kw.get("do_sample") or kw.get("inputs_embeds") is None:
            return stock(**kw)
        emb = kw["inputs_embeds"]
        n_new = int(kw["max_new_tokens"])
        warpers = _warpers(kw.get("temperature"), kw.get("top_k"), kw.get("top_p"))
        if not cuda_graph:
            return SimpleNamespace(sequences=_frame(emb, n_new, warpers))
        key = (tuple(emb.shape), emb.dtype, n_new, kw.get("temperature"), kw.get("top_k"), kw.get("top_p"))
        g = graphs.get(key)
        if g is None:
            try:
                g = graphs[key] = _GraphedFrame(lambda e: _frame(e, n_new, warpers), emb)
            except Exception:  # capture unsupported here: stay on the eager lean loop
                graphs[key] = g = False
        return SimpleNamespace(sequences=g(emb) if g else _frame(emb, n_new, warpers))

    def _frame(emb, n_new, warpers):
        dev, L = emb.device, emb.shape[1]
        cache = DynamicCache()
        seq = torch.empty((emb.shape[0], 0), dtype=torch.long, device=dev)
        out = pred.forward(cache_position=torch.arange(0, L, device=dev), past_key_values=cache, input_ids=None,
                           inputs_embeds=emb, output_hidden_states=True, use_cache=True, return_dict=True)
        for t in range(n_new):
            scores = out.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=dev)
            for w in warpers:
                scores = w(seq, scores)
            nxt = torch.multinomial(torch.nn.functional.softmax(scores, dim=-1), num_samples=1).squeeze(1)
            seq = torch.cat([seq, nxt[:, None]], dim=-1)
            if t == n_new - 1:
                break
            out = pred.forward(cache_position=torch.arange(L + t, L + t + 1, device=dev), past_key_values=cache,
                               input_ids=nxt[:, None], inputs_embeds=None, output_hidden_states=True, use_cache=True,
                               generation_steps=out.generation_steps, return_dict=True)
        return seq

    pred.generate = lean_generate
    pred._zv_fast = True
    pred._zv_stock_generate = stock
    return True


def uninstall(qwen_model) -> None:
    pred = qwen_model.talker.code_predictor
    if getattr(pred, "_zv_fast", False):
        pred.generate = pred._zv_stock_generate
        del pred._zv_stock_generate
        pred._zv_graphs.clear()  # frees the graphs' private memory pools
        del pred._zv_graphs
        pred._zv_fast = False
