"""comfy-kitchen (HIP backend) integration for the comfyui_rdna pack.

  * setup()  - at pack import, on RDNA4 route fp8 GEMMs to hipBLASLt instead of kitchen's WMMA kernel.
  * report() - the "comfy-kitchen" section of RDNA Status: version, backend states and the
               backend each hot op resolves to.
"""
from __future__ import annotations

import logging
import os
from importlib.metadata import version

import torch

from . import rdna_arch

try:
    import comfy_kitchen as ck
    from comfy_kitchen import scaled_mm_v2 as _smm
    from comfy_kitchen.exceptions import NoCapableBackendError
    CK_AVAILABLE = True
except ImportError:
    CK_AVAILABLE = False

# (registry op name, status label). MXFP8/NVFP4 quantize are ops the HIP backend lacks.
_PROBE_OPS = [
    ("quantize_per_tensor_fp8", "fp8_quant"),
    ("dequantize_per_tensor_fp8", "fp8_dequant"),
    ("stochastic_rounding_fp8", "fp8_stoch_round"),
    ("rms_rope", "rms_rope"),
    ("adaln", "adaln"),
    ("int8_linear", "int8_linear"),
    ("quantize_mxfp8", "mxfp8_quant"),
    ("quantize_nvfp4", "nvfp4_quant"),
]

_fp8_gemm_steered = False


def _state_tag(st: dict) -> str:
    if not st.get("available"):
        return "unavailable"
    return "disabled" if st.get("disabled") else "enabled"


def setup() -> None:
    """On ROCm, kitchen's scaled_mm_v2 tries its WMMA GEMM before torch._scaled_mm. That is the
    right order on RDNA3/3.5, but on RDNA4 hipBLASLt runs fp8 natively, is 1.2-1.3x faster on
    MLP-shaped GEMMs and TunableOp can tune it. Stubbing _hip_fp8_gemm makes kitchen fall through
    to torch._scaled_mm; its elementwise kernels are untouched. RDNA_KEEP_KITCHEN_FP8_GEMM=1 opts out."""
    global _fp8_gemm_steered
    if _fp8_gemm_steered or not CK_AVAILABLE or torch.version.hip is None:
        return
    arch = rdna_arch.detect()
    if not (arch["fp8"] and arch["hbl_default"]) or os.environ.get("RDNA_KEEP_KITCHEN_FP8_GEMM") == "1":
        return
    _smm._hip_fp8_gemm = lambda *a, **k: None
    _fp8_gemm_steered = True
    logging.info("[RDNA] comfy-kitchen: fp8 GEMMs routed to hipBLASLt (RDNA_KEEP_KITCHEN_FP8_GEMM=1 reverts).")


def report(arch: dict | None = None) -> tuple[list[str], list[str]]:
    """(lines, warnings) for the RDNA Status 'comfy-kitchen' section; `arch` is rdna_arch.detect()."""
    L: list[str] = []
    warn: list[str] = []
    if not CK_AVAILABLE:
        L.append("  <comfy_kitchen not importable>")
        warn.append("comfy-kitchen missing - fp8/int8 quantized ops run unaccelerated. pip install comfy-kitchen.")
        return L, warn

    states = ck.list_backends()
    L.append(f"  version         : {version('comfy-kitchen')}")
    L.append("  backends        : " + "  ".join(f"{n}={_state_tag(st)}" for n, st in states.items()))

    by_backend: dict[str, list[str]] = {}
    for op, label in _PROBE_OPS:
        try:
            b = ck.registry.get_capable_backend(op, None)
        except NoCapableBackendError:
            b = "none"
        by_backend.setdefault(b, []).append(label)
    L.append("  op dispatch     : " + " | ".join(f"{b}: {', '.join(ops)}" for b, ops in by_backend.items()))

    if torch.version.hip is None:
        return L, warn

    if _fp8_gemm_steered:
        L.append("  fp8 GEMM        : hipBLASLt (RDNA_KEEP_KITCHEN_FP8_GEMM=1 reverts)")
    else:
        L.append("  fp8 GEMM        : kitchen WMMA kernel, torch._scaled_mm fallback")

    hip_st = states.get("hip", {})
    if not (hip_st.get("available") and not hip_st.get("disabled")):
        reason = hip_st.get("unavailable_reason") or _state_tag(hip_st)
        warn.append(f"comfy-kitchen HIP backend not serving ({reason}) - fp8 quantize, RoPE/AdaLN fusions "
                    "and int8_linear run eager/triton. Update comfy-kitchen.")

    # Triton is only worth suggesting on WMMA cards; the INT8 tl.dot path hangs RDNA1/2.
    eager_ops = by_backend.get("eager", [])
    if _state_tag(states.get("triton", {})) != "enabled" and eager_ops and (arch or {}).get("wmma"):
        L.append(f"  note            : {', '.join(eager_ops)} run eager; --enable-triton-backend can serve "
                 "them from Triton (needs triton >= 3.7).")
    return L, warn
