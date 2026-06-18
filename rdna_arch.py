"""
GPU architecture detection for the comfyui_rdna pack.

Maps the ROCm gcnArchName (e.g. 'gfx1201') to an RDNA family and a few capability
flags that change which optimizations make sense:

  * wmma          - has WMMA matrix cores (RDNA3+). Affects GEMM/attention throughput
                    and how much torch.compile / hipBLASLt help.
  * fp8           - native FP8 matrix support (RDNA4 only) -> '--fast fp8_matrix_mult'.
  * hbl_default   - hipBLASLt is the DEFAULT GEMM backend (PyTorch
                    getHipblasltPreferredArchs(): RDNA4 + CDNA). Here
                    TORCH_BLAS_PREFER_HIPBLASLT=1 is redundant.
  * hbl_supported - hipBLASLt is *allowed* (PyTorch getHipblasltSupportedArchs()):
                    forcing the env causes no "unsupported architecture" override, but
                    hipBLASLt is OPT-IN (not the default) and may still fall back to
                    rocBLAS if the device wheel ships no Tensile kernels.

The hipBLASLt split mirrors the two hard-coded arch lists in PyTorch
(aten/src/ATen/cuda/detail/CUDAHooks.cpp, ROCm 7.x): RDNA3/RDNA3.5 are *supported but
not preferred* (rocBLAS stays the default), and RDNA2/older are *unsupported* (forcing
hipBLASLt warns + silently overrides back to hipBLAS/rocBLAS). The old single
`hipblaslt=True` flag on RDNA3/3.5 overstated this.

These are *capability* facts. Actual per-card performance (e.g. how much
torch.compile helps, hipBLASLt vs rocBLAS) varies with the card and model.
"""
from __future__ import annotations

import functools

import torch

# (gfx prefix, family, wmma, fp8, hbl_default, hbl_supported). Checked in order; first match wins.
_TABLE = [
    ("gfx900", "GCN/Vega", False, False, False, False),
    ("gfx906", "GCN/Vega", False, False, False, False),
    ("gfx908", "CDNA",     False, False, False, True),   # supported, not preferred
    ("gfx90a", "CDNA2",    False, False, True,  True),
    ("gfx101", "RDNA1",    False, False, False, False),  # gfx1010-1012
    ("gfx103", "RDNA2",    False, False, False, False),  # gfx1030-1036 (hipBLASLt UNSUPPORTED)
    ("gfx110", "RDNA3",    True,  False, False, True),    # gfx1100-1103 (supported, NOT default)
    ("gfx115", "RDNA3.5",  True,  False, False, True),    # gfx1150-1153 (supported>=7.0; can fall back)
    ("gfx120", "RDNA4",    True,  True,  True,  True),     # gfx1200/1201 (hipBLASLt is the default)
]

_UNKNOWN = {"arch": "?", "family": "unknown", "wmma": False, "fp8": False,
            "hbl_default": False, "hbl_supported": False, "hipblaslt": False}


@functools.lru_cache(maxsize=1)
def detect() -> dict:
    try:
        raw = torch.cuda.get_device_properties(0).gcnArchName  # 'gfx1201:xnack-'
    except Exception:
        return dict(_UNKNOWN)
    g = raw.split(":")[0]
    for prefix, fam, wmma, fp8, hbl_d, hbl_s in _TABLE:
        if g.startswith(prefix):
            return {"arch": g, "family": fam, "wmma": wmma, "fp8": fp8,
                    "hbl_default": hbl_d, "hbl_supported": hbl_s,
                    "hipblaslt": hbl_s}  # back-compat alias = "usable at all"
    return {**_UNKNOWN, "arch": g}


def default_compile() -> str:
    """Capability-based torch.compile default: inductor where there are WMMA matrix
    cores + mature Triton (RDNA3/3.5/4); 'off' on RDNA2/older where Triton/flash
    support is spottier. Actual benefit varies with the card and model."""
    return "inductor (default)" if detect()["wmma"] else "off"


def hipblaslt_status() -> str:
    a = detect()
    return "default" if a["hbl_default"] else "opt-in" if a["hbl_supported"] else "unsupported"


def summary() -> str:
    a = detect()
    return (f"{a['family']} ({a['arch']})  WMMA={a['wmma']} FP8={a['fp8']} "
            f"hipBLASLt={hipblaslt_status()}")


# --- Hybrid per-gfx-family tooltip notes (detected card first, then all RDNA families) -------
# Appended to the relevant node tooltips so each knob documents what to do on the running card
# AND on every RDNA family. Each returns a string starting with a leading space so it appends
# cleanly after existing tooltip text. detect() is lru-cached and resolved at schema-build time.

def fp8_arch_note() -> str:
    """fp8 weight_dtype guidance. fp8 *matmul* needs native fp8 matrix cores (RDNA4/gfx120x) +
    ComfyUI's SUPPORT_FP8_OPS; on RDNA3/3.5/RDNA2 there is no fp8 compute, so the fp8_* dtypes
    are VRAM-only (weights stored fp8, upcast to bf16/fp16 to run) and _fast == _e4m3fn there."""
    a = detect()
    if a["fp8"]:
        lead = f" [Detected {a['family']} ({a['arch']}): fp8 ON]"
    elif a["family"] == "unknown":
        lead = " [Detected GPU unknown]"
    else:
        lead = f" [Detected {a['family']} ({a['arch']}): VRAM-only]"
    return (lead + " Per gfx family: fp8 MATMUL is RDNA4-only (gfx120x); on RDNA3 (gfx110x), "
            "RDNA3.5 (gfx115x) and RDNA2 (gfx103x) the fp8_* dtypes are VRAM-only (no fp8 compute).")


def compile_arch_note() -> str:
    """torch.compile guidance. inductor helps where there are WMMA matrix cores + mature Triton
    (RDNA3+); on RDNA2/older Triton support is spottier so the arch default is 'off'."""
    a = detect()
    if a["wmma"]:
        lead = f" [Detected {a['family']} ({a['arch']}): inductor]"
    elif a["family"] == "unknown":
        lead = " [Detected GPU unknown]"
    else:
        lead = f" [Detected {a['family']} ({a['arch']}): off]"
    return lead + " Per gfx family: inductor on RDNA3/3.5/4 (WMMA), off on RDNA2/older."


def attention_arch_note() -> str:
    """Attention-backend guidance. flash uses the CK path on RDNA4 and the Triton path on
    RDNA3/3.5; on RDNA2 flash support is spotty. sage only wins at seq >> 4096 (lossy)."""
    a = detect()
    fam = a["family"]
    if fam in ("RDNA4", "RDNA3", "RDNA3.5"):
        lead = f" [Detected {fam} ({a['arch']}): flash]"
    elif fam == "RDNA2":
        lead = f" [Detected {fam} ({a['arch']}): spotty]"
    else:
        lead = " [Detected GPU unknown]"
    return (lead + " Per gfx family: flash = CK (RDNA4) / Triton (RDNA3/3.5), spotty on RDNA2; "
            "sage only at seq >> 4096 (lossy).")
