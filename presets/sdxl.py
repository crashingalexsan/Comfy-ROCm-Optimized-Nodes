"""RDNA loader preset for SDXL-family checkpoints (SDXL, Pony, Illustrious, NoobAI)."""
from __future__ import annotations

import comfy.sd
import folder_paths
from comfy_api.latest import io

from ..rdna_loaders import _apply, _opt_inputs, _weight_dtype_input, _weight_dtype_options


class RDNASDXLLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNASDXLLoader",
            display_name="RDNA SDXL Loader",
            category="RDNA",
            description=(
                "Loads an SDXL/Pony/Illustrious/NoobAI checkpoint, applies CLIP-skip, and applies "
                "RDNA optimizations. Outputs MODEL, CLIP, VAE. (SDXL is a unified checkpoint - this "
                "is RDNA Load Checkpoint tuned for SDXL with clip-skip.)"
            ),
            inputs=[
                io.Combo.Input("ckpt_name", options=folder_paths.get_filename_list("checkpoints")),
                io.Int.Input("clip_skip", default=-2, min=-24, max=-1, step=1,
                             tooltip="CLIP-skip (stop_at_clip_layer). -2 = standard for anime SDXL "
                                     "(Illustrious/Pony/wai); -1 = base SDXL / no skip."),
                _weight_dtype_input(
                    default="default",
                    fp8_tooltip="fp8 here only saves VRAM (no fp8 matmul on the checkpoint path). 'default' recommended.",
                    include_fp8_fast=False,
                ),
                *_opt_inputs(),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.Vae.Output("vae")],
        )

    @classmethod
    def execute(cls, ckpt_name, clip_skip, weight_dtype, compile, compile_dynamic, channels_last,
                matmul_precision, optimize_vae, vae_precision="default", attention="default", info_log=False) -> io.NodeOutput:
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model, clip, vae = comfy.sd.load_checkpoint_guess_config(
            ckpt_path, output_vae=True, output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            model_options=_weight_dtype_options(weight_dtype),
        )[:3]
        if clip is not None:
            clip = clip.clone()
            clip.clip_layer(clip_skip)
        model = _apply(model, vae, compile, compile_dynamic, channels_last, matmul_precision,
                       optimize_vae, attention, info_log, vae_precision)
        return io.NodeOutput(model, clip, vae)
