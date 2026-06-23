"""RDNA optimization nodes: torch.compile / channels_last / precision on a MODEL or VAE."""
from __future__ import annotations

from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import (
    ATTENTION_CHOICES,
    COMPILE_CHOICES,
    DYNAMIC_CHOICES,
    INFO_LOG_TIP,
    MATMUL_CHOICES,
    VAE_PRECISION_CHOICES,
    VAE_PRECISION_TIP,
    apply_vae_precision,
    optimize_model,
    optimize_vae,
)

_COMPILE_TIP = (
    "torch.compile backend/mode. 'reduce-overhead' adds HIP graphs (fragile on ROCm); "
    "'max-autotune' is slow to compile; first run per shape pays the compile cost. Requires "
    "launching WITHOUT --enable-dynamic-vram. For an fp8 model use "
    "'inductor (max-autotune-no-cudagraphs)' - fp8 expands the compute graph and the cudagraph "
    "compile modes break on it (a general torch.compile behavior, not platform-specific). The RDNA "
    "loaders set this when you pick an fp8 weight_dtype; this node has no dtype input, so pick it yourself."
)
_DYNAMIC_TIP = "Dynamic shapes. 'off' = one compile per resolution (fastest steady-state)."
_CHANNELS_TIP = "Experimental NHWC memory format for conv-heavy UNets/VAEs. Enable if it helps."
_MATMUL_TIP = ("torch.set_float32_matmul_precision; affects fp32 GEMMs only - a no-op for fp16/bf16 "
               "models. Leave 'highest' unless running an fp32 model.")
_ATTN_TIP = (
    "Force the attention backend for this model only ('default' keeps the launch-time "
    "--use-*-attention global); 'flash'/'sage' need their package installed, else it falls back "
    "to the launch default."
)


class RDNAOptimizeModel(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAOptimizeModel",
            display_name="RDNA Optimize (Model)",
            category="RDNA",
            description=(
                "Applies RDNA/ROCm runtime optimizations to a diffusion MODEL (torch.compile, "
                "channels_last, fp32 matmul precision); insert between the loader and the KSampler. "
                f"Detected GPU: {rdna_arch.summary()}."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("compile", options=COMPILE_CHOICES,
                               default=rdna_arch.default_compile(),
                               tooltip=_COMPILE_TIP + rdna_arch.compile_arch_note()),
                io.Combo.Input("compile_dynamic", options=DYNAMIC_CHOICES, default="off",
                               advanced=True, tooltip=_DYNAMIC_TIP),
                io.Boolean.Input("channels_last", default=False, advanced=True, tooltip=_CHANNELS_TIP),
                io.Combo.Input("matmul_precision", options=MATMUL_CHOICES, default="highest",
                               advanced=True, tooltip=_MATMUL_TIP),
                io.Combo.Input("attention", options=ATTENTION_CHOICES, default="default",
                               tooltip=_ATTN_TIP + rdna_arch.attention_arch_note()),
                io.Boolean.Input("info_log", default=False,
                               advanced=True, tooltip=INFO_LOG_TIP),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, compile, compile_dynamic, channels_last, matmul_precision,
                attention="default", info_log=False) -> io.NodeOutput:
        m, notes = optimize_model(model, compile, compile_dynamic, channels_last,
                                  matmul_precision, attention)
        if info_log and notes:
            print("[RDNA] Optimize(Model): " + "; ".join(notes))
        return io.NodeOutput(m)


class RDNAOptimizeVAE(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAOptimizeVAE",
            display_name="RDNA Optimize (VAE)",
            category="RDNA",
            description=(
                "Applies channels_last / torch.compile to a VAE decoder + encoder (best-effort, "
                "experimental); tiled VAE can trigger recompiles, so keep compile off unless it "
                "helps. The Model optimizer generally has more impact."
            ),
            inputs=[
                io.Vae.Input("vae"),
                io.Combo.Input("compile", options=COMPILE_CHOICES, default="off", tooltip=_COMPILE_TIP),
                io.Boolean.Input("channels_last", default=False, advanced=True, tooltip=_CHANNELS_TIP),
                io.Combo.Input("vae_precision", options=VAE_PRECISION_CHOICES, default="default",
                               advanced=True, tooltip=VAE_PRECISION_TIP),
                io.Boolean.Input("info_log", default=False,
                               advanced=True, tooltip=INFO_LOG_TIP),
            ],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def execute(cls, vae, compile, channels_last, vae_precision="default", info_log=False) -> io.NodeOutput:
        notes = []
        vnote = apply_vae_precision(vae, vae_precision, where="Optimize(VAE)")
        if vnote:
            notes.append(vnote)
        notes += optimize_vae(vae, compile, channels_last)
        if info_log and notes:
            print("[RDNA] Optimize(VAE): " + "; ".join(notes))
        return io.NodeOutput(vae)
