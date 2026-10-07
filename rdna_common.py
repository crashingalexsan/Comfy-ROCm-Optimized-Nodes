"""Shared RDNA optimize helpers: per-model torch.compile, channels_last, attention override, fp32 matmul
precision and VAE dtype. Launch-time settings (TunableOp, MIOpen, allocator) can't be changed from a node."""
from __future__ import annotations

import logging

import torch

from comfy.ldm.modules.attention import get_attention_function
from comfy_api.torch_helpers import set_torch_compile_wrapper


INFO_LOG_TIP = "Print this node's [RDNA] notes to the console."

# Opt-in max-autotune without HIP graphs. coordinate_descent_tuning can hang on some ROCm builds.
_MAX_AUTOTUNE_NO_CG_OPTS = {
    "max_autotune": True,
    "max_autotune_gemm_backends": "TRITON,ATEN",
    "coordinate_descent_tuning": True,
    "conv_1x1_as_mm": True,
    "epilogue_fusion": False,
    "triton.cudagraphs": False,
}

# label -> (backend, mode, options); torch.compile takes mode or options, never both.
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
DYNAMIC_TIP = "Dynamic shapes. 'off' = one compile per resolution (fastest steady-state)."

MATMUL_CHOICES = ["highest", "high", "medium"]
MATMUL_TIP = "fp32 matmul precision. No effect on fp16/bf16 models."
CHANNELS_TIP = "Experimental NHWC layout for conv-heavy UNets/VAEs."

# Per-model override via transformer_options["optimized_attention_override"]; "default" keeps the launch global.
# "sage" is whatever `sageattention` is installed; the RDNA4 build runs SDPA itself for small or masked calls.
ATTENTION_CHOICES = ["default", "pytorch", "sage", "sub-quadratic", "split"]
_ATTN_FN_NAME = {"pytorch": "pytorch", "sage": "sage", "sub-quadratic": "sub_quad", "split": "split"}
ATTENTION_TIP = ("Attention backend for this model only. 'default' keeps the launch --use-*-attention setting; "
                 "sage uses it too when sageattention isn't installed.")


def _skip_transformer_options_guards(guard_entries):
    # Don't guard on transformer_options (holds the attention override callable); same as core TorchCompileModel.
    return [("transformer_options" not in e.name) for e in guard_entries]


def _attention_override(sel):
    """Return (override_callable, note) forcing attention backend `sel`, or (None, note)."""
    name = _ATTN_FN_NAME.get(sel)
    if name is None:
        return None, None
    fn = get_attention_function(name, None)
    if fn is None:
        logging.warning(f"[RDNA] attention '{sel}' is not installed - using the launch default")
        return None, None

    def override(func, *args, **kwargs):  # comfy calls override(default_func, q, k, v, ...)
        return fn(*args, **kwargs)
    return override, f"attention -> {sel}"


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
    if x.ndim == 4:
        x = x.to(memory_format=torch.channels_last)
    dm = model_function.__self__.diffusion_model
    if not getattr(dm, "_rdna_channels_last", False):
        dm.to(memory_format=torch.channels_last)
        dm._rdna_channels_last = True
    return model_function(x, params["timestep"], **params["c"])


def optimize_model(model, compile_sel="off", dynamic_sel="auto",
                   channels_last=False, matmul_precision="highest", attention="default"):
    """Clone the ModelPatcher and attach the selected optimizations. Returns (clone, notes)."""
    notes = _apply_matmul_precision(matmul_precision)
    spec = COMPILE_MODES.get(compile_sel)
    m = model.clone(disable_dynamic=bool(spec))

    ov, anote = _attention_override(attention)
    if ov is not None:
        notes.append(anote)
        to = dict(m.model_options.get("transformer_options", {}))
        to["optimized_attention_override"] = ov
        m.model_options["transformer_options"] = to

    if channels_last:
        m.set_model_unet_function_wrapper(_channels_last_unet_wrapper)
        notes.append("channels_last UNet (experimental)")

    if spec:
        backend, mode, options = spec
        # Only with an attention override, so the default compile path stays untouched.
        if ov is not None:
            if options is not None:
                options = {**options, "guard_filter_fn": _skip_transformer_options_guards}
            elif mode is None:
                options = {"guard_filter_fn": _skip_transformer_options_guards}
        set_torch_compile_wrapper(model=m, backend=backend, mode=mode, options=options, dynamic=_DYNAMIC[dynamic_sel])
        notes.append(f"torch.compile {compile_sel} dynamic={dynamic_sel}")
    return m, notes


def optimize_vae(vae, compile_sel="off", channels_last=False) -> list[str]:
    """In-place channels_last / compile of a VAE's decoder and encoder."""
    notes: list[str] = []
    fsm = vae.first_stage_model
    if channels_last and not getattr(fsm, "_rdna_channels_last", False):
        for sub in ("decoder", "encoder"):
            mod = getattr(fsm, sub, None)
            if mod is not None:
                mod.to(memory_format=torch.channels_last)
        fsm._rdna_channels_last = True
        notes.append("channels_last VAE (experimental)")
    spec = COMPILE_MODES.get(compile_sel)
    if spec and not getattr(fsm, "_rdna_compiled", False):
        backend, mode, opts = spec
        compiled = True
        for sub in ("decoder", "encoder"):
            mod = getattr(fsm, sub, None)
            if mod is not None:
                try:
                    setattr(fsm, sub, torch.compile(mod, backend=backend, mode=mode, options=opts))
                except Exception as e:  # noqa: BLE001
                    compiled = False
                    notes.append(f"VAE compile {sub} failed: {e}")
        fsm._rdna_compiled = compiled
        notes.append(f"torch.compile VAE {compile_sel}")
    return notes


# VAEs have no fp8 path, so this only picks the compute dtype (comfy.sd.VAE picks it at load).
VAE_PRECISION_CHOICES = ["default", "fp16", "bf16", "fp32"]
_VAE_DTYPE_MAP = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
VAE_PRECISION_TIP = ("VAE compute dtype. 'default' = comfy's pick (honors --bf16-vae). bf16 is usually fastest on "
                     "RDNA; fp32 fixes VAEs that NaN or show artifacts. Ignored if the VAE doesn't support it.")


def _dtype_name(d) -> str:
    return str(d).rsplit(".", 1)[-1]


def apply_vae_precision(vae, precision="default"):
    """Set the VAE run dtype; 'default' leaves it as is. Returns a log note or None."""
    if vae is None or precision not in _VAE_DTYPE_MAP:
        return None
    target = _VAE_DTYPE_MAP[precision]
    cur = vae.vae_dtype
    if cur == target:
        return None
    if target not in vae.working_dtypes:
        return (f"vae_precision {precision} unsupported by this VAE "
                f"(allows {'/'.join(_dtype_name(d) for d in vae.working_dtypes)}) - kept {_dtype_name(cur)}")
    vae.first_stage_model.to(target)
    vae.vae_dtype = target
    return f"vae_dtype {_dtype_name(cur)} -> {_dtype_name(target)}"
