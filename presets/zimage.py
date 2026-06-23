"""RDNA-optimized one-node loader preset for Z-Image (load + optimize).

Mirrors the canonical ComfyUI Z-Image blueprints' Step1 "Load models" group:
  blueprints/Text to Image (Z-Image-Base).json
  blueprints/Text to Image (Z-Image-Turbo).json

Both blueprints share IDENTICAL loader wiring, so this single preset serves Base
*and* Turbo:
  * UNETLoader   -> z_image_bf16 / z_image_turbo_bf16 (blueprint widget is "default";
                    this preset overrides the weight_dtype INPUT default to fp8_e4m3fn_fast)
  * CLIPLoader   -> type "lumina2" == comfy.sd.CLIPType.LUMINA2 (qwen_3_4b.safetensors)
  * VAELoader    -> ae.safetensors

The only Base vs Turbo difference is downstream of the loaders, in the KSampler
(Base: steps 25 / cfg 4; Turbo: steps 8 / cfg 1) plus the same ModelSamplingAuraFlow
shift=3 node -- none of which is part of this loader preset.
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAZImageLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAZImageLoader",
            display_name="RDNA Z-Image Loader",
            category="RDNA",
            description=(
                "Loads Z-Image (Base or Turbo): diffusion UNet + Qwen3 text encoder "
                "(lumina2 type) + bundled ae.safetensors VAE, then applies RDNA "
                "optimizations. One preset serves both Base and Turbo (identical "
                "loaders per the blueprints; only sampler steps/cfg differ "
                "downstream). Outputs MODEL, CLIP, VAE."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders")),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the Z-Image DiT. fp8_e4m3fn_fast = fp8 "
                                "weights + fp8 matmul; 'fp8_e4m3fn' = weights only; 'default' keeps "
                                "full precision. NOTE: Z-Image is a SMALL DiT, so the fp8 benefit "
                                "is smaller than on larger DiTs.",
                ),
                *_opt_inputs(),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, unet_name, clip_name, vae_name, weight_dtype,
                compile, compile_dynamic, channels_last, matmul_precision, optimize_vae, vae_precision="default",
                attention="default", info_log=False) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))

        clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        clip = comfy.sd.load_clip(
            ckpt_paths=[clip_path],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.LUMINA2,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
