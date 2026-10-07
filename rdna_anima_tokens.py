"""Anima prompt token bucketing.

Anima's Qwen3 / T5 tokenizers do not pad, so every prompt length is a new text-encoder GEMM shape and a new
entry for shape-keyed autotuners (TunableOp, MIOpen find, torch.compile). Both token streams are padded up to a
multiple of the bucket and the pads are masked out of the LLM adapter, so outputs match unpadded (~4e-6 in fp32).
Bucket: the RDNA Anima Loader's token_bucket input, else env COMFY_ANIMA_TOKEN_BUCKET, else 0 (off).
"""
from __future__ import annotations

import logging
import os

import torch

import comfy.conds as conds
import comfy.ldm.anima.model as am
import comfy.model_base as mb
import comfy.text_encoders.anima as anima_mod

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
    """Pin a bucket on the CLIP tokenizer (shared by clip.clone()). None = follow the env default."""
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
    # Chain to the previous forward: conditioning with `qwen35_gated_run` belongs to comfyui-anima-3-8B.
    prev_forward = cls.forward

    def forward(self, x, timesteps, context, **kwargs):
        if kwargs.get("qwen35_gated_run") is not None:
            return prev_forward(self, x, timesteps, context, **kwargs)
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
    prev_extra_conds = cls.extra_conds

    def extra_conds(self, **kwargs):
        if kwargs.get("qwen35_gated_run") is not None:
            return prev_extra_conds(self, **kwargs)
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
    """Idempotent. A failed patch leaves core behaviour in place."""
    try:
        _patch_dit(am)
        _patch_model_base(mb, conds)
        _patch_tokenizer(anima_mod)
    except AttributeError as e:
        logging.warning(f"[RDNA] Anima token bucketing not installed: {e}")
        return
    logging.info(f"[RDNA] Anima token bucketing installed (env default: {env_bucket() or 'off'}).")
