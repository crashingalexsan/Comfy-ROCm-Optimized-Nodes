"""
Shared optimization helpers for the comfyui_rdna pack (RDNA2/3/3.5/4 on ROCm).

The heavy lifting (TunableOp hipBLASLt GEMM tuning, MIOpen conv tuning, attention
backend, bf16 VAE, the HIP allocator) is configured once at
process launch and can't be toggled from a node after torch initializes. What a
*node* can add per workflow is:

  * torch.compile  - fuse pointwise ops + cut kernel-launch overhead. Biggest lever
                     where it works; the benefit depends on the model and card (WMMA
                     arches RDNA3/3.5/4; uncertain on RDNA2).
  * channels_last  - NHWC memory format for conv-heavy UNets/VAEs (experimental).
  * matmul prec.   - torch.set_float32_matmul_precision for fp32 GEMMs.

All arch-agnostic in code; arch-appropriate *defaults* live in rdna_arch.py.
"""
from __future__ import annotations

import torch

try:
    from comfy_api.torch_helpers import set_torch_compile_wrapper
except Exception:  # pragma: no cover
    set_torch_compile_wrapper = None


# Per-node toggle for the node's OWN [RDNA] info logging (the console messages it prints about
# what it compiled / loaded / optimized). On by default; turn off to run a node quietly.
INFO_LOG_TIP = ("Print this node's [RDNA] info messages to the console (what it compiled / loaded / "
                "optimized). Off = run this node quietly. Default off.")


# Inductor knobs for the opt-in max-autotune choice. Kept OUT of the default so
# 'inductor (default)' stays byte-for-byte the plain inductor config.
#   max_autotune + TRITON backend -> ROCm Triton GEMM/conv autotuning (pytorch #143286)
#   coordinate_descent_tuning     -> extra pointwise search; CAN HANG on some ROCm builds
#   conv_1x1_as_mm                -> 1x1 convs as matmuls (canonical SD inductor config)
#   triton.cudagraphs=False       -> no fragile HIP graphs
_MAX_AUTOTUNE_NO_CG_OPTS = {
    "max_autotune": True,
    "max_autotune_gemm_backends": "TRITON,ATEN",
    "coordinate_descent_tuning": True,
    "conv_1x1_as_mm": True,
    "epilogue_fusion": False,
    "triton.cudagraphs": False,
}

# label -> (backend, mode, options). torch.compile forbids passing mode AND options
# together, so each choice sets at most one (the other stays None).
COMPILE_MODES = {
    "off": None,
    "inductor (default)": ("inductor", None, None),
    "inductor (max-autotune-no-cudagraphs)": ("inductor", None, _MAX_AUTOTUNE_NO_CG_OPTS),
    "inductor (reduce-overhead)": ("inductor", "reduce-overhead", None),
    "inductor (max-autotune)": ("inductor", "max-autotune", None),
    "cudagraphs": ("cudagraphs", None, None),
}
COMPILE_CHOICES = list(COMPILE_MODES)

DYNAMIC_CHOICES = ["auto", "off", "on"]
_DYNAMIC = {"auto": None, "off": False, "on": True}

MATMUL_CHOICES = ["highest", "high", "medium"]

# Per-model attention backend override. "default" keeps the launch-time global
# (--use-flash-attention etc.). The rest force a backend for THIS model only, via
# transformer_options["optimized_attention_override"] (comfy attention.py:137).
# flash suits typical image models; sage targets very long sequences (>> 4096).
ATTENTION_CHOICES = ["default", "pytorch", "flash", "sage", "sub-quadratic", "split"]
_ATTN_FN_NAME = {"pytorch": "pytorch", "flash": "flash", "sage": "sage",
                 "sub-quadratic": "sub_quad", "split": "split"}


def _skip_transformer_options_guards(guard_entries):
    # Don't let torch.compile guard on transformer_options (it carries the attention
    # override - a Python callable that would graph-break / recompile). Comfy's own
    # TorchCompileModel uses this exact pattern.
    return [("transformer_options" not in e.name) for e in guard_entries]


def _attention_override(sel):
    """Return (override_callable, note) forcing attention backend `sel`, or (None, note)."""
    name = _ATTN_FN_NAME.get(sel)
    if not name:
        return None, None  # "default"/unknown -> keep launch global
    try:
        from comfy.ldm.modules.attention import get_attention_function
        fn = get_attention_function(name, None)
    except Exception:  # noqa: BLE001
        fn = None
    if fn is None:
        return None, f"attention '{sel}' unavailable on this build - using launch default"

    def override(func, *args, **kwargs):  # comfy calls override(default_func, q, k, v, ...)
        return fn(*args, **kwargs)
    return override, f"attention -> {sel} (per-model override)"


def _apply_matmul_precision(precision: str) -> list[str]:
    notes: list[str] = []
    if precision:
        cur = torch.get_float32_matmul_precision()
        if precision != cur:
            torch.set_float32_matmul_precision(precision)
            notes.append(f"float32_matmul_precision {cur} -> {precision}")
    return notes


def _channels_last_unet_wrapper(model_function, params):
    x = params["input"]
    try:
        x = x.to(memory_format=torch.channels_last)
    except (RuntimeError, ValueError):
        pass
    base = getattr(model_function, "__self__", None)
    dm = getattr(base, "diffusion_model", None)
    if dm is not None and not getattr(dm, "_rdna_channels_last", False):
        try:
            dm.to(memory_format=torch.channels_last)
        except (RuntimeError, ValueError):
            pass
        dm._rdna_channels_last = True
    return model_function(x, params["timestep"], **params["c"])


def optimize_model(model, compile_sel="off", dynamic_sel="auto",
                   channels_last=False, matmul_precision="highest", attention="default"):
    """Clone the ModelPatcher and attach the selected optimizations. Returns (clone, notes)."""
    notes = _apply_matmul_precision(matmul_precision)
    spec = COMPILE_MODES.get(compile_sel)
    m = model.clone(disable_dynamic=bool(spec))

    ov, anote = _attention_override(attention)
    if anote:
        notes.append(anote)
    if ov is not None:
        to = dict(m.model_options.get("transformer_options", {}))
        to["optimized_attention_override"] = ov
        m.model_options["transformer_options"] = to

    if channels_last:
        m.set_model_unet_function_wrapper(_channels_last_unet_wrapper)
        notes.append("channels_last UNet (experimental)")

    if spec:
        if set_torch_compile_wrapper is None:
            notes.append("torch.compile unavailable (update ComfyUI) - skipped")
        else:
            backend, mode, options = spec
            # ONLY when an attention override is set: skip guards on transformer_options so the
            # override (a Python callable) doesn't graph-break / recompile (comfy TorchCompileModel
            # pattern). When attention='default' the default compile path is left exactly as-is.
            if ov is not None:
                if options is not None:
                    options = {**options, "guard_filter_fn": _skip_transformer_options_guards}
                elif mode is None:
                    options = {"guard_filter_fn": _skip_transformer_options_guards}
            cw = dict(model=m, backend=backend, dynamic=_DYNAMIC.get(dynamic_sel),
                      keys=["diffusion_model"])
            if options is not None:
                cw["options"] = options          # mode stays None (mutually exclusive)
            elif mode is not None:
                cw["mode"] = mode
            set_torch_compile_wrapper(**cw)
            tag = mode or ("max-autotune-no-cudagraphs" if (options and "max_autotune" in options) else "default")
            notes.append(f"torch.compile {backend}/{tag} dynamic={dynamic_sel}")
    return m, notes


def optimize_vae(vae, compile_sel="off", channels_last=False) -> list[str]:
    """Best-effort, in-place channels_last / compile of a VAE's decoder + encoder."""
    notes: list[str] = []
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None:
        return notes
    if channels_last and not getattr(fsm, "_rdna_channels_last", False):
        for sub in ("decoder", "encoder"):
            mod = getattr(fsm, sub, None)
            if mod is not None:
                try:
                    mod.to(memory_format=torch.channels_last)
                except (RuntimeError, ValueError):
                    pass
        fsm._rdna_channels_last = True
        notes.append("channels_last VAE (experimental)")
    spec = COMPILE_MODES.get(compile_sel)
    if spec and not getattr(fsm, "_rdna_compiled", False):
        backend, mode, opts = spec
        ck = {"backend": backend}
        if opts is not None:
            ck["options"] = opts
        elif mode is not None:
            ck["mode"] = mode
        for sub in ("decoder", "encoder"):
            mod = getattr(fsm, sub, None)
            if mod is not None:
                try:
                    setattr(fsm, sub, torch.compile(mod, **ck))
                except Exception as e:  # noqa: BLE001
                    notes.append(f"VAE compile {sub} failed: {e}")
        fsm._rdna_compiled = True
        notes.append(f"torch.compile VAE {backend}{('/' + mode) if mode else ''}")
    return notes


# --- VAE precision (compute dtype) override ---------------------------------------------------
# VAEs have NO fp8 path (every VAE's working_dtypes is a subset of {fp16, bf16, fp32}), so this is a
# compute-dtype override, not an fp8 weight mode. comfy.sd.VAE picks the run dtype at load (honoring
# --bf16-vae); this lets a node force it per-VAE without a global relaunch.
VAE_PRECISION_CHOICES = ["default", "fp16", "bf16", "fp32"]
_VAE_DTYPE_MAP = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
VAE_PRECISION_TIP = (
    "VAE decode/encode dtype. 'default' = comfy's pick (honors --bf16-vae). fp16/bf16/fp32 force it "
    "for this VAE only: bf16 is usually fastest on RDNA; fp32 fixes a VAE that NaNs/artifacts in "
    "lower precision; fp16 only if the VAE supports it. Kept at default if the VAE doesn't support "
    "the chosen dtype. fp8 does not apply to VAEs."
)


def _dtype_name(d) -> str:
    return str(d).rsplit(".", 1)[-1] if d is not None else "?"


def apply_vae_precision(vae, precision="default", where="VAE"):
    """Re-cast a loaded VAE's run dtype to fp16/bf16/fp32, validated against vae.working_dtypes.
    'default' / unknown / unsupported -> no change. Returns a one-line note (for logging) or None.

    comfy stores the VAE run dtype in vae.vae_dtype and casts vae.first_stage_model to it at load
    (sd.py:925-926); we mirror that. working_dtypes is the set the VAE math supports - forcing an
    unsupported dtype would break/NaN, so we refuse it and keep the current dtype."""
    if vae is None or precision in (None, "default") or precision not in _VAE_DTYPE_MAP:
        return None
    target = _VAE_DTYPE_MAP[precision]
    cur = getattr(vae, "vae_dtype", None)
    if cur == target:
        return None
    working = getattr(vae, "working_dtypes", None)
    if working and target not in working:
        return (f"vae_precision {precision} unsupported by this VAE "
                f"(allows {'/'.join(_dtype_name(d) for d in working)}) - kept {_dtype_name(cur)}")
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None:
        return None
    try:
        fsm.to(target)
        vae.vae_dtype = target
    except Exception as e:  # noqa: BLE001
        return f"vae_precision cast to {precision} failed: {e}"
    return f"vae_dtype {_dtype_name(cur)} -> {precision}"
