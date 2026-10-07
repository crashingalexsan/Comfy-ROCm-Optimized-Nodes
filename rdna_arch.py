"""Maps gcnArchName (e.g. 'gfx1201') to an RDNA family and capability flags: wmma (matrix cores, RDNA3+),
fp8 (fp8 matmul, RDNA4), hbl_default / hbl_supported (hipBLASLt is the default / allowed GEMM backend, mirroring
PyTorch's getHipblasltPreferredArchs / getHipblasltSupportedArchs in CUDAHooks.cpp)."""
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
            "hbl_default": False, "hbl_supported": False}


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
                    "hbl_default": hbl_d, "hbl_supported": hbl_s}
    return {**_UNKNOWN, "arch": g}


def default_compile() -> str:
    return "inductor (default)" if detect()["wmma"] else "off"


def hipblaslt_status() -> str:
    a = detect()
    return "default" if a["hbl_default"] else "opt-in" if a["hbl_supported"] else "unsupported"


def summary() -> str:
    a = detect()
    return (f"{a['family']} ({a['arch']})  WMMA={a['wmma']} FP8={a['fp8']} "
            f"hipBLASLt={hipblaslt_status()}")


# Tooltip suffixes: the detected card first, then guidance per family. Each starts with a space.

def fp8_arch_note() -> str:
    a = detect()
    if a["fp8"]:
        lead = f" [Detected {a['family']} ({a['arch']}): fp8 ON]"
    elif a["family"] == "unknown":
        lead = " [Detected GPU unknown]"
    else:
        lead = f" [Detected {a['family']} ({a['arch']}): VRAM-only]"
    return lead + " fp8 matmul needs RDNA4 (gfx120x); on RDNA3/3.5/2 the fp8_* dtypes only save VRAM."


def compile_arch_note() -> str:
    a = detect()
    if a["wmma"]:
        lead = f" [Detected {a['family']} ({a['arch']}): inductor]"
    elif a["family"] == "unknown":
        lead = " [Detected GPU unknown]"
    else:
        lead = f" [Detected {a['family']} ({a['arch']}): off]"
    return lead + " Per gfx family: inductor on RDNA3/3.5/4 (WMMA), off on RDNA2/older."


def attention_arch_note() -> str:
    a = detect()
    fam = a["family"]
    if fam == "RDNA4":
        lead = f" [Detected {fam} ({a['arch']}): sage]"
    elif fam == "unknown":
        lead = " [Detected GPU unknown]"
    else:
        lead = f" [Detected {fam} ({a['arch']}): pytorch]"
    return (lead + " RDNA4: sage with the RDNA4 SageAttention build is ~1.2-1.9x faster than SDPA from ~1k tokens "
            "(int8/fp8, lossy); small or masked calls use SDPA. Other GPUs: pytorch (SDPA).")
