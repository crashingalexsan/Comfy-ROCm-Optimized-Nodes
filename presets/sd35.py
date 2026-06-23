"""RDNA-optimized loader-preset for SD3.5 (Stable Diffusion 3.5), split-loading path.

Loads the MMDiT diffusion model + the THREE SD3 text encoders (clip_g, clip_l, t5xxl) +
the SD3 VAE, then applies RDNA optimizations. CLIP type = comfy.sd.CLIPType.SD3 (the
DualCLIPLoader 'sd3' recipe is clip-l/clip-g/t5 in any pair; the official triple uses all
three - this preset wires all three for full quality, fp8 t5 optional via the model files).

NOTE: if you use the ALL-IN-ONE sd3.5_large.safetensors checkpoint (DiT + clips + VAE in
one file), use **RDNA Load Checkpoint** instead - this preset is for the split layout that
lets you pick an fp8 t5 to save VRAM.
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNASD35Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNASD35Loader",
            display_name="RDNA SD3.5 Loader",
            category="RDNA",
            description=(
                "Loads SD3.5 (split): MMDiT diffusion model + triple CLIP (clip_g + clip_l + "
                "t5xxl, sd3 type) + SD3 VAE, then applies RDNA optimizations. Outputs MODEL, "
                "CLIP, VAE. For the all-in-one sd3.5 checkpoint use RDNA Load Checkpoint."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name1", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="clip_g (or any of the 3 SD3 encoders)."),
                io.Combo.Input("clip_name2", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="clip_l."),
                io.Combo.Input("clip_name3", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="t5xxl (fp8_e4m3fn scaled saves VRAM)."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the SD3.5 MMDiT. fp8_e4m3fn_fast = fp8 "
                                "weights + fp8 matmul; 'fp8_e4m3fn' = weights only; 'default' keeps "
                                "the file's dtype.",
                ),
                *_opt_inputs(),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, unet_name, clip_name1, clip_name2, clip_name3, vae_name, weight_dtype,
                compile, compile_dynamic, channels_last, matmul_precision, optimize_vae, vae_precision="default",
                attention="default", info_log=False) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))

        clip_paths = [folder_paths.get_full_path_or_raise("text_encoders", c)
                      for c in (clip_name1, clip_name2, clip_name3)]
        clip = comfy.sd.load_clip(
            ckpt_paths=clip_paths,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.SD3,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
