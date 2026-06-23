"""Bundled RDNA-optimized loaders for SDXL and Anima (load + optimize in one node)."""
from __future__ import annotations

import torch

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import (
    ATTENTION_CHOICES,
    COMPILE_CHOICES,
    DYNAMIC_CHOICES,
    INFO_LOG_TIP,
    MATMUL_CHOICES,
    VAE_PRECISION_CHOICES,
    VAE_PRECISION_TIP,
    apply_vae_precision,
    optimize_model,
    optimize_vae,
)

# weight_dtype combo: either a fp8 weight cast OR a forced fp16/bf16/fp32 compute precision.
# 'default' lets comfy auto-pick the unet dtype; fp8_e4m3fn_fast adds fp8 matmul (RDNA4); the
# bare float dtypes FORCE comfy's unet dtype via model_options['dtype'] (honored directly at
# comfy/sd.py:1853 + :1997, after which comfy still derives the right manual_cast).
_WEIGHT_DTYPES = ["default", "fp16", "bf16", "fp32",
                  "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]

# Same list minus the fp8 matmul variant. comfy reads `fp8_optimizations` only on the
# diffusion-model path (sd.py:2033); the unified-checkpoint path (load_state_dict_guess_config)
# honors `dtype` but NOT that flag, so fp8_e4m3fn_fast would silently behave as a weight-only
# cast there. Checkpoint/SDXL loaders use this list to avoid advertising a no-op.
_WEIGHT_DTYPES_NO_FAST = ["default", "fp16", "bf16", "fp32", "fp8_e4m3fn", "fp8_e5m2"]

_DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}

# Appended to every weight_dtype tooltip (after the model-specific fp8 text + the fp8 arch note).
_COMPUTE_DTYPE_NOTE = (
    " Set fp16/bf16/fp32 to FORCE the UNet compute precision instead of a weight cast: comfy "
    "normally auto-picks it (on AMD that choice is order-based), so this only overrides it for "
    "this model. Opt-in - forcing fp16 on a bf16-trained DiT can overflow/NaN, and fp32 is slow "
    "+ VRAM-heavy. Leave 'default' to let comfy choose."
)


def _opt_inputs(include_vae_opt: bool = True, compile_default=None) -> list:
    """Shared RDNA optimization inputs. `include_vae_opt` is for loaders that also output a VAE;
    `compile_default` overrides the compile default (e.g. 'off' for video models that recompile
    per frame-count). When None, uses the arch-chosen default."""
    cdef = compile_default if compile_default is not None else rdna_arch.default_compile()
    if compile_default == "off":  # video presets: variable frame counts recompile per length
        compile_tip = ("torch.compile the UNet(s). Defaults to 'off' here: variable frame counts force a "
                       "recompile per video length and inductor HIP graphs are fragile, so compile "
                       "usually costs more than it saves. Opt in only when pinning one "
                       "resolution+length (try compile_dynamic='on'). Requires launching WITHOUT "
                       "--enable-dynamic-vram.")
    else:
        compile_tip = "torch.compile the UNet. Requires launching WITHOUT --enable-dynamic-vram."
    compile_tip += rdna_arch.compile_arch_note()
    compile_tip += (" If you pick any fp8 weight_dtype, compile is auto-corrected to "
                    "'inductor (max-autotune-no-cudagraphs)' on input change - fp8 expands the compute "
                    "graph and the cudagraph compile modes break on it (a general torch.compile "
                    "behavior, not platform-specific).")
    inputs = [
        io.Combo.Input("compile", options=COMPILE_CHOICES, default=cdef, tooltip=compile_tip),
        io.Combo.Input("compile_dynamic", options=DYNAMIC_CHOICES, default="off", advanced=True,
                       tooltip="Dynamic shapes. 'off' = one compile per resolution (fastest steady-state)."),
        io.Boolean.Input("channels_last", default=False, advanced=True,
                         tooltip="Experimental NHWC memory format for conv-heavy UNets/VAEs. Enable if it helps."),
        io.Combo.Input("matmul_precision", options=MATMUL_CHOICES, default="highest", advanced=True,
                       tooltip="torch.set_float32_matmul_precision; affects fp32 GEMMs only - a no-op "
                               "for fp16/bf16 models. Leave 'highest' unless running an fp32 model."),
    ]
    if include_vae_opt:
        inputs.append(io.Boolean.Input("optimize_vae", default=False, advanced=True,
                      tooltip="Also apply channels_last to the VAE decoder/encoder (experimental)."))
        inputs.append(io.Combo.Input("vae_precision", options=VAE_PRECISION_CHOICES, default="default",
                      advanced=True, tooltip=VAE_PRECISION_TIP))
    inputs.append(io.Combo.Input("attention", options=ATTENTION_CHOICES, default="default", advanced=True,
                  tooltip="Force the attention backend for this model only ('default' keeps the "
                          "launch-time --use-*-attention global); 'flash'/'sage' need their package "
                          "installed, else it falls back to the launch default."
                          + rdna_arch.attention_arch_note()))
    inputs.append(io.Boolean.Input("info_log", default=False,
                  advanced=True, tooltip=INFO_LOG_TIP))
    return inputs


def _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
           optimize_vae_flag, attention="default", info_log=False, vae_precision="default"):
    model, notes = optimize_model(model, compile, compile_dynamic, channels_last,
                                  matmul_precision, attention)
    vnote = apply_vae_precision(vae, vae_precision, where="Loader VAE")
    if vnote:
        notes.append(vnote)
    if optimize_vae_flag:
        notes += optimize_vae(vae, compile_sel="off", channels_last=True)
    if info_log and notes:
        print("[RDNA] Loader: " + "; ".join(notes))
    return model


def _weight_dtype_options(weight_dtype: str) -> dict:
    """Map the weight_dtype widget to comfy model_options. fp8_e4m3fn_fast also turns on fp8
    matmul; fp16/bf16/fp32 force the unet compute dtype; 'default' leaves comfy's auto-pick."""
    opts: dict = {}
    if weight_dtype == "fp8_e4m3fn_fast":
        opts["dtype"] = torch.float8_e4m3fn
        opts["fp8_optimizations"] = True
    elif weight_dtype in _DTYPE_MAP:
        opts["dtype"] = _DTYPE_MAP[weight_dtype]
    return opts


def _weight_dtype_input(default: str, fp8_tooltip: str, include_fp8_fast: bool = True):
    """Shared weight_dtype / compute-precision combo. `fp8_tooltip` is the model-specific fp8
    guidance; the fp8 per-gfx-family note and the compute-dtype note are appended here so every
    loader/preset stays consistent. Set `include_fp8_fast=False` for unified-checkpoint loaders,
    whose comfy load path can't enable fp8 matmul (so the _fast variant is dropped)."""
    options = _WEIGHT_DTYPES if include_fp8_fast else _WEIGHT_DTYPES_NO_FAST
    return io.Combo.Input("weight_dtype", options=options, default=default, advanced=True,
                          tooltip=fp8_tooltip + rdna_arch.fp8_arch_note() + _COMPUTE_DTYPE_NOTE)


class RDNACheckpointLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNACheckpointLoader",
            display_name="RDNA Load Checkpoint",
            category="RDNA",
            description=(
                "Loads any checkpoint (SD1.5 / SDXL / SD3 / Pony / Illustrious / ...) via comfy's "
                "guess-config loader and applies RDNA optimizations in one node. Outputs MODEL, CLIP, VAE."
            ),
            inputs=[
                io.Combo.Input("ckpt_name", options=folder_paths.get_filename_list("checkpoints")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="Weight/compute dtype for the checkpoint's UNet. 'fp8_e4m3fn'/"
                                "'fp8_e5m2' load weights in fp8 to save VRAM (compute stays bf16/fp16). "
                                "Note: comfy's unified-checkpoint path can't enable fp8 matmul, so fp8 "
                                "here is a VRAM cast only - load a DiT via RDNA Load Diffusion Model for "
                                "fp8_e4m3fn_fast. 'default' keeps the model's own dtype.",
                    include_fp8_fast=False,
                ),
                *_opt_inputs(),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, ckpt_name, weight_dtype, compile, compile_dynamic, channels_last, matmul_precision,
                optimize_vae, vae_precision="default", attention="default", info_log=False) -> io.NodeOutput:
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model, clip, vae = comfy.sd.load_checkpoint_guess_config(
            ckpt_path, output_vae=True, output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            model_options=_weight_dtype_options(weight_dtype),
        )[:3]
        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)


class RDNADiffusionModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNADiffusionModelLoader",
            display_name="RDNA Load Diffusion Model",
            category="RDNA",
            description=(
                "Loads any diffusion model / UNet / DiT (Flux, SD3, Wan, Qwen-Image, Anima, "
                "SDXL-unet, ...) from models/diffusion_models and applies RDNA optimizations. "
                "Outputs MODEL only - pair with stock CLIP/VAE loaders (or RDNA VAE Decode (Tiled))."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for any UNet/DiT. 'fp8_e4m3fn_fast' = weights + "
                                "fp8 matmul; 'fp8_e4m3fn' = weights only; 'default' keeps the "
                                "model's own dtype.",
                ),
                *_opt_inputs(include_vae_opt=False),
            ],
            outputs=[io.Model.Output("model")],
        )

    @classmethod
    def execute(cls, unet_name, weight_dtype, compile, compile_dynamic, channels_last,
                matmul_precision, attention="default", info_log=False) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))
        model, notes = optimize_model(model, compile, compile_dynamic, channels_last,
                                      matmul_precision, attention)
        if info_log and notes:
            print("[RDNA] Load Diffusion Model: " + "; ".join(notes))
        return io.NodeOutput(model)
