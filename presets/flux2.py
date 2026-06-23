"""RDNA-optimized loader-preset for Flux.2 Dev.

Wiring from the canonical blueprint ``blueprints/Text to Image (Flux.2 Dev).json``:
UNETLoader + a SINGLE CLIPLoader (Flux.2 uses one Mistral-based text encoder, type "flux2"
-> comfy.sd.CLIPType.FLUX2, distinct from Flux.1's dual clip_l+t5) + VAELoader, then RDNA
optimizations. Outputs MODEL, CLIP, VAE.
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAFlux2Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAFlux2Loader",
            display_name="RDNA Flux.2 Loader",
            category="RDNA",
            description=(
                "Loads Flux.2 Dev: diffusion UNet + single Flux.2 CLIP (flux2 type, Mistral "
                "text encoder) + VAE, then applies RDNA optimizations. Outputs MODEL, CLIP, VAE. "
                "(Flux.2 uses one text encoder, unlike Flux.1's dual clip_l+t5xxl.)"
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="Flux.2 text encoder (single)."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the large Flux.2 DiT. fp8_e4m3fn_fast "
                                "= fp8 weights + fp8 matmul; 'fp8_e4m3fn' = weights only; 'default' "
                                "keeps full precision (correct for the official fp8mixed/scaled "
                                "Flux.2 file - its baked scales already drive fp8 matmul).",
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
            clip_type=comfy.sd.CLIPType.FLUX2,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
