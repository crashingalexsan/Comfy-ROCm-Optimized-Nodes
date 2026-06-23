"""RDNA-optimized loader-preset for Cosmos Predict2 (NVIDIA Cosmos image/video DiT), split path.

Loads the Cosmos DiT + a single old-t5xxl text encoder (CLIPType.COSMOS) + the Cosmos VAE, then
applies RDNA optimizations. Outputs MODEL, CLIP, VAE.

compile defaults to the arch choice (inductor on WMMA), tuned for the Predict2 image models. If
you load a Cosmos video model, set compile='off' - variable frame counts recompile per length.
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNACosmosLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNACosmosLoader",
            display_name="RDNA Cosmos Loader",
            category="RDNA",
            description=(
                "Loads Cosmos Predict2 (NVIDIA Cosmos image/video DiT): diffusion model + single "
                "old-t5xxl CLIP (cosmos type) + Cosmos VAE, then applies RDNA optimizations. "
                "Outputs MODEL, CLIP, VAE. For a Cosmos video model set compile off (variable "
                "frame counts recompile per length)."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="oldt5_xxl (the Cosmos T5 text encoder)."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae"),
                               tooltip="The Cosmos VAE."),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the Cosmos DiT. fp8_e4m3fn_fast = fp8 weights "
                                "+ fp8 matmul; 'fp8_e4m3fn' = weights only; 'default' keeps the "
                                "file's dtype.",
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
            clip_type=comfy.sd.CLIPType.COSMOS,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
