"""RDNA-optimized loader-preset for Flux.1 Dev (load + optimize in one node).

Wiring mirrors blueprints/Text to Image (Flux.1 Dev).json:
  * UNETLoader      -> flux1-dev.safetensors (models/diffusion_models)
  * DualCLIPLoader  -> clip_l.safetensors + t5xxl (models/text_encoders), type "flux"
  * VAELoader       -> ae.safetensors (models/vae)

The blueprint leaves weight_dtype at "default", but this preset defaults to
fp8_e4m3fn_fast: Flux.1 Dev is a 12B DiT and RDNA4 has native fp8, so the fp8 weight
cast + fp8 matmul is the better steady-state choice on this stack (override to
"default" for full precision, or for a pre-scaled fp8 Flux file). Built on the
RDNAAnimaLoader template (V3 io.ComfyNode).
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAFluxLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAFluxLoader",
            display_name="RDNA Flux Loader",
            category="RDNA",
            description=(
                "Loads Flux.1 Dev: diffusion UNet (flux1-dev) + dual CLIP (clip_l + t5xxl, "
                "flux type) + Flux VAE (ae.safetensors), then applies RDNA optimizations. "
                "Outputs MODEL, CLIP, VAE."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models")),
                io.Combo.Input("clip_name1", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="First Flux text encoder (e.g. t5xxl)."),
                io.Combo.Input("clip_name2", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="Second Flux text encoder (e.g. clip_l)."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 weight cast for the 12B Flux DiT. fp8_e4m3fn_fast = "
                                "fp8 weights + fp8 matmul; 'fp8_e4m3fn' = weights only (bf16 "
                                "compute); 'default' keeps full precision (use for a pre-scaled "
                                "fp8 Flux file).",
                ),
                *_opt_inputs(),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, unet_name, clip_name1, clip_name2, vae_name, weight_dtype,
                compile, compile_dynamic, channels_last, matmul_precision, optimize_vae, vae_precision="default",
                attention="default", info_log=False) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=_weight_dtype_options(weight_dtype))

        clip_path1 = folder_paths.get_full_path_or_raise("text_encoders", clip_name1)
        clip_path2 = folder_paths.get_full_path_or_raise("text_encoders", clip_name2)
        clip = comfy.sd.load_clip(
            ckpt_paths=[clip_path1, clip_path2],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.FLUX,
        )

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
