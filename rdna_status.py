"""RDNA Status node: reports the GPU arch and which ROCm performance paths are engaged."""
from __future__ import annotations

import glob
import importlib.metadata
import os
import warnings

import torch

import comfy.model_management as mm
from comfy.cli_args import args
from comfy.quant_ops import QuantizedTensor
from comfy_api.latest import io

from . import rdna_arch, rdna_kitchen
from .rdna_common import INFO_LOG_TIP


def _gib(n) -> str:
    return f"{n / (1024 ** 3):.2f} GiB"


def _count_lines(path: str) -> int:
    n = 0
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            n += buf.count(b"\n")
    return n


def _read_file_validators(path: str) -> dict:
    """Leading 'Validator,KEY,VALUE' rows of a TunableOp CSV."""
    out: dict = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.rstrip("\n").split(",")
            if len(parts) >= 3 and parts[0] == "Validator":
                out[parts[1]] = parts[2]
            else:
                break
    return out


def _blas_backend(arch) -> tuple:
    """BLAS backend torch actually uses; a tiny fp16 GEMM triggers the 'unsupported architecture' override."""
    warns: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eff = str(torch.backends.cuda.preferred_blas_library()).rsplit(".", 1)[-1]
        x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
        torch.matmul(x, x)
        torch.cuda.synchronize()
    if any("unsupported architecture" in str(c.message).lower() for c in caught):
        warns.append(f"hipBLASLt requested but {arch['family']} is unsupported - "
                     f"PyTorch overrode the BLAS backend to hipBLAS/rocBLAS.")
    served = {"Cublaslt": "hipBLASLt", "Cublas": "rocBLAS/hipBLAS", "Ck": "CK"}.get(eff, eff)
    return served, warns


def build_report(model=None) -> str:
    L: list[str] = []
    warn: list[str] = []
    env = os.environ.get

    def head(t):
        L.append("")
        L.append(t)
        L.append("-" * len(t))

    val = dict(torch.cuda.tunable.get_validators())
    arch = rdna_arch.detect()

    head("Architecture")
    L.append(f"  family          : {arch['family']}  ({arch['arch']})")
    L.append(f"  WMMA / FP8      : {arch['wmma']} / {arch['fp8']}")
    fp8c = mm.supports_fp8_compute()
    L.append(f"  fp8 compute     : {fp8c}" + ("" if fp8c else
             "   ('fp8_e4m3fn_fast' runs bf16)"))
    if arch["fp8"] and not fp8c:
        warn.append("fp8 compute is OFF on this RDNA4 card - 'fp8_e4m3fn_fast' runs a bf16 GEMM. "
                    "ComfyUI auto-enables it on gfx120x with torch>=2.7 and ROCm>=6.4 - check those.")
    served, bw = _blas_backend(arch)
    L.append(f"  BLAS backend    : {served}   (hipBLASLt: {rdna_arch.hipblaslt_status()}; "
             f"compile default: {rdna_arch.default_compile()})")
    warn.extend(bw)
    if arch["family"] == "unknown":
        warn.append("Unrecognized GPU arch - node defaults are conservative (compile off).")
    pref = env("TORCH_BLAS_PREFER_HIPBLASLT")
    if pref == "1" and not arch["hbl_supported"]:
        warn.append(f"TORCH_BLAS_PREFER_HIPBLASLT=1 but hipBLASLt is UNSUPPORTED on {arch['family']} "
                    f"- PyTorch silently uses rocBLAS. Drop the env on this arch.")
    elif pref == "1" and arch["hbl_supported"] and not arch["hbl_default"]:
        warn.append(f"TORCH_BLAS_PREFER_HIPBLASLT=1 on {arch['family']}: hipBLASLt is OPT-IN here "
                    f"(not the default) and not guaranteed to beat rocBLAS on this arch.")
    elif pref == "1" and arch["hbl_default"]:
        L.append("  note            : TORCH_BLAS_PREFER_HIPBLASLT=1 is redundant (hipBLASLt already default here).")

    head("Device & versions")
    try:
        dev = mm.get_torch_device()
        props = torch.cuda.get_device_properties(dev)
        L.append(f"  device          : {props.name}")
        L.append(f"  total VRAM      : {_gib(props.total_memory)}")
    except Exception as e:
        L.append(f"  device          : <error: {e}>")
    L.append(f"  torch           : {torch.__version__}")
    L.append(f"  HIP             : {torch.version.hip}  (validator {val.get('HIP_VERSION', '?')})")
    L.append(f"  rocBLAS         : {val.get('ROCBLAS_VERSION', '?')}")
    L.append(f"  hipBLASLt       : {val.get('HIPBLASLT_VERSION', '?')}")
    try:
        import triton
        L.append(f"  triton          : {triton.__version__}")
    except Exception:
        L.append("  triton          : <not importable> (torch.compile inductor unavailable)")

    head("comfy-kitchen (quant / fusion kernels)")
    klines, kwarns = rdna_kitchen.report(arch)
    L.extend(klines)
    warn.extend(kwarns)

    head("Attention backend")
    sage = mm.sage_attention_enabled()
    pyt = mm.pytorch_attention_enabled()
    active = ("sage" if sage else "flash" if mm.flash_attention_enabled() else "pytorch" if pyt else
              "split" if args.use_split_cross_attention else
              "sub-quadratic" if args.use_quad_cross_attention else "default")
    L.append(f"  active (UNet)   : {active}")
    try:
        sage_info = importlib.metadata.version("sageattention")
    except importlib.metadata.PackageNotFoundError:
        sage_info = "not installed"
    try:
        import rdna4_sage
        usable = rdna4_sage.is_available(mm.get_torch_device())
        sage_info += (f"  (RDNA4 build, kernels usable={usable}, head dims "
                      f"{'/'.join(map(str, rdna4_sage.HEAD_DIMS))}; small/masked calls run SDPA)")
        if sage and not usable:
            warn.append("SageAttention RDNA4 kernels are not usable on this GPU - every sage call runs SDPA.")
    except ImportError:
        if sage_info != "not installed":
            sage_info += "  (upstream build)"
    L.append(f"  sageattention   : {sage_info}")
    L.append(f"  pytorch sdpa    : unet={pyt}  vae={mm.pytorch_attention_enabled_vae()}")
    L.append(f"  env: AOTRITON_EXPERIMENTAL={env('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL','<unset>')}")
    img_dir = os.path.join(os.path.dirname(torch.__file__), "lib", "aotriton.images")
    try:
        imgs = sorted(d[4:] for d in os.listdir(img_dir) if d.startswith("amd-gfx"))
    except FileNotFoundError:
        imgs = []
    L.append(f"  aotriton images : {imgs or '<none>'}")
    a = arch["arch"]
    covered = a != "?" and any(a.startswith(g.rstrip("x")) for g in imgs)
    if not covered and pyt:
        warn.append(f"PyTorch SDPA enabled but no AOTriton image for {a} in this torch wheel - "
                    f"SDPA falls back to the slow math backend.")
    if not covered and not sage:
        warn.append(f"No AOTriton image for {a} and no sage - attention is unaccelerated. "
                    f"Install SageAttention (RDNA4) or a torch wheel with amd-{a[:-1]}x images.")
    if not (sage or pyt):
        warn.append("No optimized attention backend active (no sage/pytorch sdpa).")

    head("TunableOp (hipBLASLt GEMM tuning)")
    t = torch.cuda.tunable
    try:
        enabled, tuning, fn = t.is_enabled(), t.tuning_is_enabled(), t.get_filename()
        L.append(f"  enabled         : {enabled}")
        L.append(f"  tuning (record) : {tuning}")
        L.append(f"  filename        : {fn or '<unset>'}")
        try:
            nres = len(t.get_results())
            L.append(f"  results loaded  : {nres}")
        except Exception as e:
            nres = -1
            L.append(f"  results loaded  : <error: {e}>")
        diskfile, rows = None, 0
        for cand in filter(None, [fn, fn and fn.replace('.csv', '0.csv')]):
            if os.path.isfile(cand):
                rows = _count_lines(cand)
                diskfile = cand
                L.append(f"  file rows/size  : {rows} rows, {_gib(os.path.getsize(cand))}")
                break
        if val:
            L.append("  validators      : " + ", ".join(f"{k}={v}" for k, v in sorted(val.items())))
        # TunableOp reads the CSV on the first GEMM, so a valid file shows 0 results until then.
        if diskfile and nres == 0 and rows > len(val) + 1:
            fvals = _read_file_validators(diskfile)
            mism = [k for k, v in fvals.items() if str(val.get(k, "")) != str(v)]
            base = os.path.basename(diskfile)
            if fvals and not mism:
                warn.append(f"TunableOp file {base} is valid but not loaded yet - run one generation and re-check.")
            else:
                detail = "; ".join(f"{k}: file={fvals.get(k)!r} run={val.get(k, '')!r}" for k in mism) \
                         or "ROCm/torch/hipBLASLt/arch changed"
                warn.append(f"TunableOp file {base} has {rows} rows but 0 results loaded - validator MISMATCH "
                            f"[{detail}]; file IGNORED. Re-tune with PYTORCH_TUNABLEOP_TUNING=1.")
        if "ROCM_VERSION" in val and not val["ROCM_VERSION"]:
            warn.append("TunableOp ROCM_VERSION validator is blank - known bug can break CSV reload (#160874).")
        gcn = val.get("GCN_ARCH_NAME")
        if gcn and arch["arch"] != "?" and gcn != arch["arch"]:
            warn.append(f"TunableOp file was tuned for {gcn}, not {arch['arch']} - it will be ignored.")
        ufn = env("PYTORCH_TUNABLEOP_UNTUNED_FILENAME", "tunableop_untuned.csv")
        for u in (ufn, ufn.replace(".csv", "0.csv")):
            if os.path.isfile(u):
                L.append(f"  untuned backlog : {_count_lines(u)} shapes missing from the tuned DB "
                         f"({os.path.basename(u)}) - set PYTORCH_TUNABLEOP_TUNING=1 to tune them")
                break
        if not enabled:
            warn.append("TunableOp disabled - launch with PYTORCH_TUNABLEOP_ENABLED=1 to use it.")
    except Exception as e:
        L.append(f"  <error: {e}>")

    head("MIOpen (conv tuning)")
    L.append(f"  COMFYUI_ENABLE_MIOPEN : {env('COMFYUI_ENABLE_MIOPEN', '<unset>')}   FIND_MODE: {env('MIOPEN_FIND_MODE', '<unset>')}")
    naive_off = all(env(f"MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_{x}") == "0" for x in ("FWD", "BWD", "WRW"))
    L.append(f"  FIND_ENFORCE: {env('MIOPEN_FIND_ENFORCE','<unset>')}   LOG_LEVEL: {env('MIOPEN_LOG_LEVEL','<unset>')}   "
             f"SEARCH_CUTOFF: {env('MIOPEN_SEARCH_CUTOFF','<unset>')}   naive_off: {naive_off}")
    db_dir = os.path.join(os.path.expanduser("~"), ".miopen", "db")
    dbs = sorted(glob.glob(os.path.join(db_dir, "*.udb.txt")) + glob.glob(os.path.join(db_dir, "*.ufdb.txt")))
    for p in dbs:
        L.append(f"  {os.path.basename(p):40s} {_count_lines(p)} rows")
    if dbs and ".HIP." in os.path.basename(dbs[0]):
        tag = os.path.basename(dbs[0]).split(".HIP.")[1].split(".")[0]
        L.append(f"  db build tag      : HIP.{tag} (re-tune with MIOPEN_FIND_ENFORCE=3 if MIOpen was upgraded - new tag = empty DB)")
    if not dbs:
        L.append(f"  <no user DB at {db_dir}>")
    if env("COMFYUI_ENABLE_MIOPEN") != "1":
        warn.append("COMFYUI_ENABLE_MIOPEN != 1 - MIOpen conv tuning path may be off.")
    if env("MIOPEN_FIND_MODE") == "3" and env("MIOPEN_FIND_ENFORCE") is None:
        warn.append("MIOPEN_FIND_MODE=3 (HYBRID) in daily use stalls mid-generation on any un-tuned shape "
                    "(full solver search). Use FIND_MODE=2 for daily; keep 3 only for tune mode.")
    if naive_off and env("MIOPEN_FIND_ENFORCE") is None:
        warn.append("Naive conv solvers disabled WITHOUT tune mode - risk of 'no applicable solver' on odd "
                    "shapes (MIOpen #3509). Disable them only while tuning.")

    head("Precision & allocator")
    L.append(f"  prefer_hipblaslt env  : {env('TORCH_BLAS_PREFER_HIPBLASLT', '<unset>')}")
    L.append(f"  float32 matmul prec   : {torch.get_float32_matmul_precision()}")
    L.append(f"  HIP alloc conf        : {env('PYTORCH_HIP_ALLOC_CONF', '<unset>')}")
    if "expandable_segments:True" not in (env("PYTORCH_HIP_ALLOC_CONF") or ""):
        warn.append("expandable_segments:True not set in PYTORCH_HIP_ALLOC_CONF (helps fragmentation/OOM).")

    head("Memory")
    try:
        dev = mm.get_torch_device()
        free_b, total_b = torch.cuda.mem_get_info(dev)
        L.append(f"  free / total    : {_gib(free_b)} / {_gib(total_b)}")
    except Exception as e:
        L.append(f"  <error: {e}>")

    if model is not None:
        head("Model (input)")
        tck = model.model_options.get("torch_compile_kwargs")
        L.append(f"  torch.compile   : {tck if tck else 'not applied'}")
        md = model.model_dtype()
        L.append(f"  dtype           : {md}")
        if md in (torch.float8_e4m3fn, torch.float8_e5m2) and not fp8c:
            warn.append("Model weights are fp8 but fp8 compute is gated off - GEMMs run bf16 "
                        "via manual_cast (VRAM saved, no speedup, small dequant tax).")
        # model_dtype() reports the compute dtype; count QuantizedTensor weights to show the kitchen path is live.
        # Any module weight, not just nn.Linear: MixedPrecisionOps.Linear subclasses nn.Module directly.
        n_total = n_quant = 0
        layouts: dict = {}
        for mod in model.model.diffusion_model.modules():
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor):
                continue
            n_total += 1
            if isinstance(w, QuantizedTensor):
                n_quant += 1
                lay = str(w._layout_cls)
                layouts[lay] = layouts.get(lay, 0) + 1
        if n_quant:
            lays = ", ".join(f"{k} x{v}" for k, v in sorted(layouts.items()))
            L.append(f"  quant weights   : {n_quant}/{n_total} weighted layers are QuantizedTensor "
                     f"({lays}) -> comfy-kitchen dispatch")
        elif n_total:
            L.append(f"  quant weights   : none ({n_total} weighted layers are plain tensors; "
                     "kitchen quant kernels only engage on QuantizedTensor weights)")

    head("Checks")
    if warn:
        for w in warn:
            L.append(f"  WARN: {w}")
    else:
        L.append("  OK: all expected performance paths look engaged.")
    return "\n".join(L)


class RDNAStatus(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAStatus",
            display_name="RDNA Status / Verify",
            category="RDNA",
            description=(
                "Reports the detected GPU arch + active ROCm/PyTorch performance paths (attention, "
                "TunableOp, MIOpen, precision, VRAM), printed to the console and returned as a string. "
                "Connect a model to also report its torch.compile + dtype state."
            ),
            inputs=[
                io.Model.Input("model", optional=True),
                io.Boolean.Input("info_log", default=False,
                               advanced=True, tooltip=INFO_LOG_TIP),
            ],
            outputs=[io.String.Output(display_name="report")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, model=None, info_log=False) -> io.NodeOutput:
        report = build_report(model)
        if info_log:
            print("\n===== RDNA Status =====\n" + report + "\n=======================\n")
        return io.NodeOutput(report)
