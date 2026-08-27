"""Anima prompt token bucketing - keeps the text-encoder GEMM shape set finite.

Anima's Qwen3 / T5 tokenizers do not pad, so every distinct prompt length is a new GEMM
shape (M = token count) for the 28-layer Qwen3-0.6B encoder and the 6-layer LLM adapter.
With a shape-keyed autotuner (ROCm TunableOp, MIOpen find, cudnn.benchmark, torch.compile
without dynamic shapes) that means an unbounded tuning DB / recompile stream: every new
prompt is a fresh shape. SDXL never has this problem because CLIP pads to 77.

This module rounds both token streams up to a multiple of `bucket` (default 64 => shapes
64/128/192/256/...). It is output-preserving:
  * Qwen pads (id 151643) get attention_mask=0 from core's process_tokens, and Qwen3 is
    causal, so the real-token hidden states are untouched.
  * T5 pads (id 0) carry weight 0.0 so the adapter rows at those positions are zeroed -
    exactly what core's zero-pad-to-512 produces - and both pad sets are masked out of the
    LLM adapter's self/cross attention (core calls the adapter with no masks, so this is
    the part that needs patching; LLMAdapter.forward already accepts them).
  Verified on gfx1201 in fp32: padded vs unpadded DiT context differs by ~4e-6 (kernel
  rounding), pad rows exactly 0, bucket 64 == bucket 128 bitwise.

Everything here is a runtime patch of core (no ComfyUI edits), installed once at pack
import by install(). Bucket resolution order per CLIP object:
  1. `clip.tokenizer.rdna_token_bucket` (set by the RDNA Anima Loader's token_bucket input)
  2. env COMFY_ANIMA_TOKEN_BUCKET (global default, e.g. from start-rocm.bat)
  3. 0 = off (core behaviour)
Masks are only passed to the adapter when something is actually padded, so with
bucketing off the path is byte-identical to core.
"""
from __future__ import annotations

import logging
import os

import torch

_installed = False
_ATTR = "rdna_token_bucket"
_T5_PAD = 0


def env_bucket() -> int:
    try:
        return max(0, int(os.environ.get("COMFY_ANIMA_TOKEN_BUCKET", "0")))
    except ValueError:
        return 0


def bucket_for(tokenizer) -> int:
    b = getattr(tokenizer, _ATTR, None)
    return env_bucket() if b is None else max(0, int(b))


def set_bucket(clip, bucket) -> None:
    """Pin a bucket on a CLIP object's tokenizer (survives clip.clone(); the tokenizer is
    shared by reference). None = follow the env default."""
    tok = getattr(clip, "tokenizer", None)
    if tok is None:
        return
    if bucket is None:
        if hasattr(tok, _ATTR):
            delattr(tok, _ATTR)
    else:
        setattr(tok, _ATTR, int(bucket))


def _pad_to_bucket(batches, bucket, pad_token, pad_weight):
    if bucket <= 0:
        return batches
    out = []
    for b in batches:
        b = list(b)
        target = -(-len(b) // bucket) * bucket
        if b and len(b[0]) == 3:  # (token, weight, word_id)
            pad = (pad_token, pad_weight, 0)
        else:
            pad = (pad_token, pad_weight)
        b.extend([pad] * (target - len(b)))
        out.append(b)
    return out


# ----------------------------------------------------------------------------- patches
def _patch_tokenizer(anima_mod) -> None:
    cls = anima_mod.AnimaTokenizer
    orig = cls.tokenize_with_weights
    if getattr(orig, "_rdna_bucketed", False):
        return

    def tokenize_with_weights(self, text: str, return_word_ids=False, **kwargs):
        out = orig(self, text, return_word_ids, **kwargs)
        bucket = bucket_for(self)
        if bucket > 0:
            out["qwen3_06b"] = _pad_to_bucket(out["qwen3_06b"], bucket, self.qwen3_06b.pad_token, 1.0)
            out["t5xxl"] = _pad_to_bucket(out["t5xxl"], bucket, self.t5xxl.pad_token, 0.0)
        return out

    tokenize_with_weights._rdna_bucketed = True
    cls.tokenize_with_weights = tokenize_with_weights


def _patch_dit(am) -> None:
    """Anima.preprocess_text_embeds / forward: accept + forward adapter masks."""
    cls = am.Anima
    if getattr(cls, "_rdna_masked", False):
        return

    def preprocess_text_embeds(self, text_embeds, text_ids, t5xxl_weights=None,
                               source_attention_mask=None, target_attention_mask=None):
        if text_ids is None:
            return text_embeds
        out = self.llm_adapter(text_embeds, text_ids,
                               target_attention_mask=target_attention_mask,
                               source_attention_mask=source_attention_mask)
        if t5xxl_weights is not None:
            out = out * t5xxl_weights
        if out.shape[1] < 512:
            out = torch.nn.functional.pad(out, (0, 0, 0, 512 - out.shape[1]))
        return out

    parent_forward = am.MiniTrainDIT.forward

    def forward(self, x, timesteps, context, **kwargs):
        t5xxl_ids = kwargs.pop("t5xxl_ids", None)
        source_mask = kwargs.pop("text_source_attention_mask", None)
        target_mask = kwargs.pop("text_target_attention_mask", None)
        if t5xxl_ids is not None:
            context = self.preprocess_text_embeds(context, t5xxl_ids, t5xxl_weights=kwargs.pop("t5xxl_weights", None),
                                                  source_attention_mask=source_mask, target_attention_mask=target_mask)
        return parent_forward(self, x, timesteps, context, **kwargs)

    cls.preprocess_text_embeds = preprocess_text_embeds
    cls.forward = forward
    cls._rdna_masked = True


def _patch_model_base(mb, conds) -> None:
    """model_base.Anima.extra_conds: build masks from the padded tokens and hand them on."""
    cls = mb.Anima
    if getattr(cls, "_rdna_masked", False):
        return
    base_extra_conds = mb.BaseModel.extra_conds

    def extra_conds(self, **kwargs):
        out = base_extra_conds(self, **kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        t5xxl_ids = kwargs.get("t5xxl_ids", None)
        t5xxl_weights = kwargs.get("t5xxl_weights", None)
        device = kwargs["device"]
        if cross_attn is not None:
            if t5xxl_ids is not None:
                if t5xxl_weights is not None:
                    t5xxl_weights = t5xxl_weights.unsqueeze(0).unsqueeze(-1).to(cross_attn)
                t5xxl_ids = t5xxl_ids.unsqueeze(0)

                source_mask = None
                target_mask = None
                attention_mask = kwargs.get("attention_mask", None)
                if attention_mask is not None and torch.numel(attention_mask) != attention_mask.sum():
                    source_mask = attention_mask.to(device=device, dtype=torch.bool)
                t5_valid = t5xxl_ids != _T5_PAD
                if not torch.all(t5_valid):
                    target_mask = t5_valid.to(device=device)

                if torch.is_inference_mode_enabled():  # if not we are training
                    cross_attn = self.diffusion_model.preprocess_text_embeds(
                        cross_attn.to(device=device, dtype=self.get_dtype_inference()),
                        t5xxl_ids.to(device=device),
                        t5xxl_weights=t5xxl_weights.to(device=device, dtype=self.get_dtype_inference()),
                        source_attention_mask=source_mask, target_attention_mask=target_mask)
                else:
                    out['t5xxl_ids'] = conds.CONDRegular(t5xxl_ids)
                    out['t5xxl_weights'] = conds.CONDRegular(t5xxl_weights)
                    if source_mask is not None:
                        out['text_source_attention_mask'] = conds.CONDRegular(source_mask)
                    if target_mask is not None:
                        out['text_target_attention_mask'] = conds.CONDRegular(target_mask)

            out['c_crossattn'] = conds.CONDRegular(cross_attn)
        return out

    cls.extra_conds = extra_conds
    cls._rdna_masked = True


def install() -> None:
    """Idempotent. Never raises - a failed patch just leaves core behaviour in place."""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        import comfy.conds as conds
        import comfy.ldm.anima.model as am
        import comfy.model_base as mb
        import comfy.text_encoders.anima as anima_mod
        for name in ("MiniTrainDIT", "Anima", "LLMAdapter"):
            if not hasattr(am, name):
                raise RuntimeError(f"core comfy.ldm.anima.model has no {name} - layout changed")
        _patch_dit(am)
        _patch_model_base(mb, conds)
        _patch_tokenizer(anima_mod)
        b = env_bucket()
        logging.info(f"[RDNA] Anima token bucketing installed (env default: {b if b else 'off'}; "
                     "RDNA Anima Loader 'token_bucket' overrides per workflow).")
    except Exception as e:  # noqa: BLE001 - must never block node registration
        logging.warning(f"[RDNA] Anima token bucketing not installed: {e}")
