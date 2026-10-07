"""RDNA optimization nodes: torch.compile / channels_last / precision on a MODEL or VAE."""
from __future__ import annotations

from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import (
    ATTENTION_CHOICES,
    ATTENTION_TIP,
    CHANNELS_TIP,
    COMPILE_CHOICES,
    DYNAMIC_CHOICES,
    DYNAMIC_TIP,
    INFO_LOG_TIP,
    MATMUL_CHOICES,
    MATMUL_TIP,
    VAE_PRECISION_CHOICES,
    VAE_PRECISION_TIP,
    apply_vae_precision,
    optimize_model,
    optimize_vae,
)

_COMPILE_TIP = ("torch.compile backend/mode; the first run per shape compiles. reduce-overhead/cudagraphs use HIP "
                "graphs (fragile on ROCm). For fp8 models pick 'inductor (max-autotune-no-cudagraphs)'.")


class RDNAOptimizeModel(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAOptimizeModel",
            display_name="RDNA Optimize (Model)",
            category="RDNA",
            description=(
                "torch.compile, channels_last, fp32 matmul precision and attention backend for a MODEL; "
                f"place between the loader and the sampler. Detected GPU: {rdna_arch.summary()}."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("compile", options=COMPILE_CHOICES,
                               default=rdna_arch.default_compile(),
                               tooltip=_COMPILE_TIP + rdna_arch.compile_arch_note()),
                io.Combo.Input("compile_dynamic", options=DYNAMIC_CHOICES, default="off",
                               advanced=True, tooltip=DYNAMIC_TIP),
                io.Boolean.Input("channels_last", default=False, advanced=True, tooltip=CHANNELS_TIP),
                io.Combo.Input("matmul_precision", options=MATMUL_CHOICES, default="highest",
                               advanced=True, tooltip=MATMUL_TIP),
                io.Combo.Input("attention", options=ATTENTION_CHOICES, default="default",
                               tooltip=ATTENTION_TIP + rdna_arch.attention_arch_note()),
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
                "channels_last, torch.compile and compute dtype for a VAE (experimental). Tiled decodes "
                "recompile per tile shape, so keep compile off unless it helps."
            ),
            inputs=[
                io.Vae.Input("vae"),
                io.Combo.Input("compile", options=COMPILE_CHOICES, default="off", tooltip=_COMPILE_TIP),
                io.Boolean.Input("channels_last", default=False, advanced=True, tooltip=CHANNELS_TIP),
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
        vnote = apply_vae_precision(vae, vae_precision)
        if vnote:
            notes.append(vnote)
        notes += optimize_vae(vae, compile, channels_last)
        if info_log and notes:
            print("[RDNA] Optimize(VAE): " + "; ".join(notes))
        return io.NodeOutput(vae)
