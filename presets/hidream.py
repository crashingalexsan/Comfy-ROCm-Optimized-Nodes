"""RDNA-optimized loader-preset for HiDream (HiDream-I1 image DiT), split-loading path.

Loads the HiDream DiT + its FOUR text encoders (long clip-l, long clip-g, t5xxl,
llama_8b_3.1_instruct) + the HiDream/Flux VAE, then applies RDNA optimizations. Mirrors comfy's
QuadrupleCLIPLoader exactly: load_clip auto-detects the four encoders from their state dicts, so
no clip_type is passed (the 4-encoder path in comfy/sd.py builds the HiDream CLIP). Outputs
MODEL, CLIP, VAE.

NOTE: an all-in-one HiDream checkpoint (DiT + encoders + VAE in one file) loads via
**RDNA Load Checkpoint** instead; this preset is for the split layout.
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAHiDreamLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAHiDreamLoader",
            display_name="RDNA HiDream Loader",
            category="RDNA",
            description=(
                "Loads HiDream (HiDream-I1 image DiT): diffusion model + quad CLIP (long clip-l + "
                "long clip-g + t5xxl + llama_8b_3.1_instruct) + VAE, then applies RDNA "
                "optimizations. Outputs MODEL, CLIP, VAE. For an all-in-one HiDream checkpoint use "
                "RDNA Load Checkpoint."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name1", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="long clip-l."),
                io.Combo.Input("clip_name2", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="long clip-g."),
                io.Combo.Input("clip_name3", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="t5xxl (fp8_e4m3fn scaled saves VRAM)."),
                io.Combo.Input("clip_name4", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="llama_8b_3.1_instruct."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae"),
                               tooltip="The HiDream VAE (the Flux ae.safetensors VAE)."),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the HiDream DiT. fp8_e4m3fn_fast = fp8 weights "
                                "+ fp8 matmul; 'fp8_e4m3fn' = weights only; 'default' keeps the "
                                "file's dtype.",
                ),
                *_opt_inputs(),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, unet_name, clip_name1, clip_name2, clip_name3, clip_name4, vae_name,
                weight_dtype, compile, compile_dynamic, channels_last, matmul_precision,
                optimize_vae, vae_precision="default", attention="default", info_log=False) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))

        clip_paths = [folder_paths.get_full_path_or_raise("text_encoders", c)
                      for c in (clip_name1, clip_name2, clip_name3, clip_name4)]
        clip = comfy.sd.load_clip(
            ckpt_paths=clip_paths,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
