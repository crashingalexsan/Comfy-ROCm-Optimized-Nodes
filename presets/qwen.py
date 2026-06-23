"""RDNA-optimized loader preset for the official Qwen-Image (load + optimize in one node).

Mirrors the canonical ComfyUI Qwen-Image workflows
(blueprints/"Text to Image (Qwen-Image).json" and "...(Qwen-Image 2512).json"):
  * UNETLoader  -> qwen_image_fp8_e4m3fn.safetensors, weight_dtype widget = "default"
                   (the fp8 cast is baked into the checkpoint, so the dtype widget stays
                   "default"; flip to fp8_* only for a non-fp8 .safetensors).
  * CLIPLoader  -> single CLIP qwen_2.5_vl_7b_fp8_scaled.safetensors, type widget = "qwen_image"
                   => comfy.sd.CLIPType.QWEN_IMAGE.
  * VAELoader   -> qwen_image_vae.safetensors.

This is the OFFICIAL Qwen-Image (Alibaba's 20B MMDiT, Qwen2.5-VL text encoder via
CLIPType.QWEN_IMAGE) - distinct from RDNAAnimaLoader, which loads waiANIMA with a Qwen3
text encoder under CLIPType.STABLE_DIFFUSION.
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAQwenImageLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAQwenImageLoader",
            display_name="RDNA Qwen-Image Loader",
            category="RDNA",
            description=(
                "Loads the official Qwen-Image: diffusion UNet (qwen_image_fp8_e4m3fn) + "
                "Qwen2.5-VL text encoder (qwen_image CLIP type) + Qwen-Image VAE, then applies "
                "RDNA optimizations. Outputs MODEL, CLIP, VAE. (Distinct from RDNA Anima Loader.)"
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders")),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="Kept 'default': a scaled-fp8 checkpoint (qwen_image_fp8_e4m3fn) "
                                "already runs fp8 matmul WITH its baked scales (ComfyUI picks the fp8 "
                                "ops from the checkpoint's quant config, not this widget), so forcing "
                                "fp8_e4m3fn_fast wouldn't speed it up - it would only override the unet "
                                "dtype. For a non-scaled (bf16) Qwen checkpoint, pick fp8_e4m3fn_fast "
                                "to get the fp8 matmul speedup.",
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
            clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
