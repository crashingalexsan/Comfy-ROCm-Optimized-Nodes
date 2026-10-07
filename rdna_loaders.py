"""Generic RDNA loaders (checkpoint, diffusion model) and the helpers shared with presets/."""
from __future__ import annotations

import torch

import comfy.sd
import folder_paths
from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import (
    ATTENTION_CHOICES,
    ATTENTION_TIP,
    CHANNELS_TIP,
    COMPILE_CHOICES,
    DYNAMIC_CHOICES,
    DYNAMIC_TIP,
    INFO_LOG_TIP,
    MATMUL_CHOICES,
    MATMUL_TIP,
    VAE_PRECISION_CHOICES,
    VAE_PRECISION_TIP,
    apply_vae_precision,
    optimize_model,
    optimize_vae,
)

# 'default' = comfy's pick; fp16/bf16/fp32 force the UNet dtype; fp8_* cast weights (fp8_e4m3fn_fast adds fp8 matmul).
_WEIGHT_DTYPES = ["default", "fp16", "bf16", "fp32",
                  "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]

# The checkpoint loader ignores fp8_optimizations, so it doesn't offer _fast.
_WEIGHT_DTYPES_NO_FAST = ["default", "fp16", "bf16", "fp32", "fp8_e4m3fn", "fp8_e5m2"]

_DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}

_COMPUTE_DTYPE_NOTE = (" fp16/bf16/fp32 force this model's compute dtype instead (fp16 on a bf16-trained DiT can NaN; "
                       "fp32 is slow).")


def _opt_inputs(include_vae_opt: bool = True, compile_default=None) -> list:
    cdef = compile_default if compile_default is not None else rdna_arch.default_compile()
    if compile_default == "off":
        compile_tip = ("Off by default for video: each new length recompiles. Opt in for a fixed size "
                       "(try compile_dynamic='on').")
    else:
        compile_tip = "torch.compile the UNet."
    compile_tip += rdna_arch.compile_arch_note()
    compile_tip += " Any fp8 weight_dtype switches this to 'inductor (max-autotune-no-cudagraphs)'."
    inputs = [
        io.Combo.Input("compile", options=COMPILE_CHOICES, default=cdef, tooltip=compile_tip),
        io.Combo.Input("compile_dynamic", options=DYNAMIC_CHOICES, default="off", advanced=True, tooltip=DYNAMIC_TIP),
        io.Boolean.Input("channels_last", default=False, advanced=True, tooltip=CHANNELS_TIP),
        io.Combo.Input("matmul_precision", options=MATMUL_CHOICES, default="highest", advanced=True, tooltip=MATMUL_TIP),
    ]
    if include_vae_opt:
        inputs.append(io.Boolean.Input("optimize_vae", default=False, advanced=True,
                      tooltip="Also apply channels_last to the VAE (experimental)."))
        inputs.append(io.Combo.Input("vae_precision", options=VAE_PRECISION_CHOICES, default="default",
                      advanced=True, tooltip=VAE_PRECISION_TIP))
    inputs.append(io.Combo.Input("attention", options=ATTENTION_CHOICES, default="default", advanced=True,
                  tooltip=ATTENTION_TIP + rdna_arch.attention_arch_note()))
    inputs.append(io.Boolean.Input("info_log", default=False,
                  advanced=True, tooltip=INFO_LOG_TIP))
    return inputs


def _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
           optimize_vae_flag, attention="default", info_log=False, vae_precision="default"):
    model, notes = optimize_model(model, compile, compile_dynamic, channels_last,
                                  matmul_precision, attention)
    vnote = apply_vae_precision(vae, vae_precision)
    if vnote:
        notes.append(vnote)
    if vae is not None and optimize_vae_flag:
        notes += optimize_vae(vae, compile_sel="off", channels_last=True)
    if info_log and notes:
        print("[RDNA] Loader: " + "; ".join(notes))
    return model


def _weight_dtype_options(weight_dtype: str) -> dict:
    opts: dict = {}
    if weight_dtype == "fp8_e4m3fn_fast":
        opts["dtype"] = torch.float8_e4m3fn
        opts["fp8_optimizations"] = True
    elif weight_dtype in _DTYPE_MAP:
        opts["dtype"] = _DTYPE_MAP[weight_dtype]
    return opts


def _weight_dtype_input(default: str, fp8_tooltip: str, include_fp8_fast: bool = True):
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
                    fp8_tooltip="UNet weight dtype. fp8 here only saves VRAM (checkpoints can't use fp8 matmul; "
                                "use RDNA Load Diffusion Model for fp8_e4m3fn_fast).",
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
                    fp8_tooltip="UNet/DiT weight dtype. fp8_e4m3fn_fast = fp8 weights + fp8 matmul; "
                                "fp8_e4m3fn = weights only.",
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
        return io.NodeOutput(_apply(model, None, compile, compile_dynamic, channels_last, matmul_precision,
                                    False, attention, info_log))
