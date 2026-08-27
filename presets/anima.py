"""RDNA-optimized one-node loader-preset for waiANIMA (Qwen3 text encoder + Qwen-Image VAE)."""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .. import rdna_anima_tokens
from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options

# Patch core's Anima tokenizer / adapter once at pack import so bucketing (and the env
# default COMFY_ANIMA_TOKEN_BUCKET) also applies to core CLIPLoader-based Anima workflows.
rdna_anima_tokens.install()


class RDNAAnimaLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAAnimaLoader",
            display_name="RDNA Anima Loader",
            category="RDNA",
            description=(
                "Loads waiANIMA: diffusion UNet + Qwen3 text encoder (stable_diffusion type) "
                "+ Qwen-Image VAE, then applies RDNA optimizations. Outputs MODEL, CLIP, VAE."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders")),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the Anima DiT. fp8_e4m3fn_fast = fp8 "
                                "weights + fp8 matmul; 'fp8_e4m3fn' = weights only (bf16 compute); "
                                "'default' keeps full precision.",
                ),
                *_opt_inputs(),
                io.Int.Input(
                    "token_bucket", default=64, min=0, max=512, step=8, advanced=True,
                    tooltip="Pad prompt token counts (Qwen3 + T5 streams) up to a multiple of this so "
                            "the text-encoder / LLM-adapter GEMM shapes are a finite set instead of one "
                            "new shape per prompt length (matters for TunableOp / MIOpen / torch.compile "
                            "tuning DBs). Padded positions are attention-masked - output is unchanged. "
                            "0 = off (core behaviour). Env COMFY_ANIMA_TOKEN_BUCKET sets the default "
                            "for core CLIPLoader workflows.",
                ),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, unet_name, clip_name, vae_name, weight_dtype,
                compile, compile_dynamic, channels_last, matmul_precision, optimize_vae, vae_precision="default",
                attention="default", info_log=False, token_bucket=64) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))

        clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        clip = comfy.sd.load_clip(
            ckpt_paths=[clip_path],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
        )
        rdna_anima_tokens.set_bucket(clip, token_bucket)

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
