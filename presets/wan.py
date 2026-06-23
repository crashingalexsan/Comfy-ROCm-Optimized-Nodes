"""RDNA-optimized loader-preset for Wan 2.2 (Alibaba's open video diffusion model).

Wiring is taken verbatim from the canonical ComfyUI blueprints
``blueprints/Text to Video (Wan 2.2).json`` and ``blueprints/Image to Video (Wan 2.2).json``:

  * two diffusion UNets - a *high-noise* and a *low-noise* expert
    (e.g. wan2.2_t2v_high_noise_14B_fp8_scaled / ..._low_noise_14B_fp8_scaled).
    Both blueprints load both and route them through separate KSamplerAdvanced
    passes, so this node loads BOTH and outputs two MODELs (high, low).
  * CLIP   : umt5_xxl_fp8_e4m3fn_scaled.safetensors, CLIPLoader ``type="wan"``
             -> comfy.sd.CLIPType.WAN.
  * VAE    : wan_2.1_vae.safetensors (Wan 2.2 reuses the 2.1 VAE).
  * weight_dtype default "default" (the blueprint UNETLoaders use "default";
    the fp8 already lives in the checkpoint weights).

VIDEO / torch.compile caveat
----------------------------
Wan generates a *variable* number of frames (the ``length`` widget). torch.compile
traces shapes, so a new frame count -> a fresh recompile, and inductor's HIP/CUDA
graphs are fragile across those shape changes. For an interactive video preset that
churn usually costs more than it saves, so the ``compile`` input DEFAULTS TO "off"
here (overriding the arch-chosen default from ``_opt_inputs()`` / rdna_arch). The
input is still exposed so a user who pins a single resolution+length can opt back in
(try ``compile_dynamic="on"`` to reduce per-length recompiles).
"""
from __future__ import annotations

import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNAWanLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAWanLoader",
            display_name="RDNA Wan 2.2 Loader",
            category="RDNA",
            description=(
                "Loads Wan 2.2 (open video model) in one node: the two diffusion UNets "
                "(high-noise + low-noise experts), the umt5_xxl text encoder (wan CLIP "
                "type) and the wan_2.1 VAE, then applies RDNA optimizations. Outputs "
                "MODEL (high-noise), MODEL (low-noise), CLIP, VAE - feed each MODEL to "
                "its own sampler pass as in the Wan 2.2 blueprints. compile defaults to "
                "off (variable video length triggers recompiles and HIP graphs are fragile, "
                "usually costing more than they save); opt in for a pinned size."
            ),
            inputs=[
                io.Combo.Input("unet_name", options=folder_paths.get_filename_list("diffusion_models"),
                               tooltip="High-noise expert UNet (e.g. wan2.2_*_high_noise_14B_fp8_scaled)."),
                io.Combo.Input("unet_name_low", options=folder_paths.get_filename_list("diffusion_models"),
                               tooltip="Low-noise expert UNet (e.g. wan2.2_*_low_noise_14B_fp8_scaled)."),
                io.Combo.Input("clip_name", options=folder_paths.get_filename_list("text_encoders"),
                               tooltip="umt5_xxl text encoder (loaded as wan CLIP type)."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae"),
                               tooltip="Wan VAE (wan_2.1_vae.safetensors)."),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="Kept 'default': Wan 2.2 fp8_scaled already runs fp8 matmul with its "
                                "baked scales (ComfyUI picks the fp8 ops from the checkpoint's quant "
                                "config, not this widget), so fp8_e4m3fn_fast wouldn't speed it up - "
                                "it would only override the unet dtype. For a non-scaled (bf16) Wan "
                                "checkpoint, pick fp8_e4m3fn_fast to engage fp8 matmul.",
                ),
                *_opt_inputs(compile_default="off"),
            ],
            outputs=[
                io.Model.Output("model_high", display_name="MODEL (high-noise)"),
                io.Model.Output("model_low", display_name="MODEL (low-noise)"),
                io.Clip.Output("clip"),
                io.Vae.Output("vae"),
            ],
        )

    @classmethod
    def execute(cls, unet_name, unet_name_low, clip_name, vae_name, weight_dtype,
                compile, compile_dynamic, channels_last, matmul_precision, optimize_vae, vae_precision="default",
                attention="default", info_log=False) -> io.NodeOutput:
        dtype_opts = _weight_dtype_options(weight_dtype)

        # High-noise expert UNet.
        unet_high_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model_high = comfy.sd.load_diffusion_model(unet_high_path, model_options=dtype_opts)

        # Low-noise expert UNet.
        unet_low_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name_low)
        model_low = comfy.sd.load_diffusion_model(unet_low_path, model_options=dtype_opts)

        # umt5_xxl text encoder, loaded as the Wan CLIP type (CLIPLoader type="wan").
        clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        clip = comfy.sd.load_clip(
            ckpt_paths=[clip_path],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.WAN,
        )

        # wan_2.1 VAE.
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

        # Optimize each expert (compile defaults off for video - see module docstring).
        # optimize_vae is shared and applied once (idempotent guard inside optimize_vae).
        model_high = _apply(model_high, vae, compile, compile_dynamic, channels_last,
                            matmul_precision, optimize_vae, attention, info_log, vae_precision)
        model_low = _apply(model_low, vae, compile, compile_dynamic, channels_last,
                           matmul_precision, optimize_vae, attention, info_log)
        return io.NodeOutput(model_high, model_low, clip, vae)
