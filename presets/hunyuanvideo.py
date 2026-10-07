"""RDNA loader preset for HunyuanVideo (UNet + dual CLIP + VAE). Compile defaults off for video."""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAHunyuanVideoLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAHunyuanVideoLoader",
            display_name="RDNA HunyuanVideo Loader",
            category="RDNA",
            description=(
                "Loads HunyuanVideo (open video model): diffusion UNet + dual CLIP "
                "(llava-llama3 + clip_l, hunyuan_video type) + VAE, then applies RDNA "
                "optimizations. Outputs MODEL, CLIP, VAE. compile defaults to off (variable "
                "video length triggers recompiles and HIP graphs are fragile); opt in for a pinned size."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name1", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="llava-llama3 text encoder (the main HunyuanVideo encoder)."),
                io.Combo.Input("clip_name2", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="clip_l."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="fp8_e4m3fn_fast",
                    fp8_tooltip="fp8_e4m3fn_fast = fp8 weights + fp8 matmul for a bf16 or plain-fp8 DiT. "
                                "Pick 'default' for scaled-fp8 files (their baked scales already use fp8 matmul).",
                ),
                *_opt_inputs(compile_default="off"),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, unet_name, clip_name1, clip_name2, vae_name, weight_dtype,
                compile, compile_dynamic, channels_last, matmul_precision, optimize_vae, vae_precision="default",
                attention="default", info_log=False) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))

        clip_paths = [folder_paths.get_full_path_or_raise("text_encoders", c)
                      for c in (clip_name1, clip_name2)]
        clip = comfy.sd.load_clip(
            ckpt_paths=clip_paths,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.HUNYUAN_VIDEO,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
