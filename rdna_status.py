"""RDNA Status / verify node.

Reports the detected GPU arch + capabilities and whether every performance path is
actually engaged on this ROCm build: versions, attention backend, TunableOp state +
loaded rows, MIOpen DBs, allocator, precision, VRAM. Flags silent fallbacks and
arch/tunable-file mismatches.
"""
from __future__ import annotations

import glob
import os

import torch

from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import INFO_LOG_TIP


def _gib(n) -> str:
    try:
        return f"{n / (1024 ** 3):.2f} GiB"
    except TypeError:
        return "?"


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
    """The 'Validator,KEY,VALUE' header rows a TunableOp CSV was written with. Comparing
    these to the live runtime validators separates a real mismatch (re-tune needed) from a
    valid file that simply hasn't been read into this session yet."""
    out: dict = {}
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(",")
                if len(parts) >= 3 and parts[0] == "Validator":
                    out[parts[1]] = parts[2]
                else:
                    break  # validators are only the leading rows
    except Exception:
        pass
    return out


def _tunable_validators() -> dict:
    try:
        return {k: v for k, v in torch.cuda.tunable.get_validators()}
    except Exception:
        return {}


def _blas_backend(arch) -> tuple:
    """Best-effort: the BLAS backend torch will actually use + override warnings.

    preferred_blas_library() reports the *preference*; a tiny fp16 GEMM forces the
    'unsupported architecture' override to fire (and emit its warning) if it will.
    """
    warns: list = []
    eff = "?"
    try:
        import warnings as _w
        bk = torch.backends.cuda
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            try:
                eff = str(bk.preferred_blas_library()).rsplit(".", 1)[-1]
            except Exception:
                eff = "?"
            try:
                x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
                torch.matmul(x, x)
                torch.cuda.synchronize()
            except Exception:
                pass
        if any("unsupported architecture" in str(c.message).lower() for c in caught):
            warns.append(f"hipBLASLt requested but {arch['family']} is unsupported - "
                         f"PyTorch overrode the BLAS backend to hipBLAS/rocBLAS.")
    except Exception as e:
        return f"<probe failed: {e}>", warns
    served = {"Cublaslt": "hipBLASLt", "Cublas": "rocBLAS/hipBLAS", "Ck": "CK"}.get(eff, eff)
    return served, warns


def build_report(model=None) -> str:
    import comfy.model_management as mm
    from comfy.cli_args import args

    L: list[str] = []
    warn: list[str] = []
    env = os.environ.get

    def head(t):
        L.append("")
        L.append(t)
        L.append("-" * len(t))

    val = _tunable_validators()
    arch = rdna_arch.detect()

    # ---- Architecture ----
    head("Architecture")
    L.append(f"  family          : {arch['family']}  ({arch['arch']})")
    L.append(f"  WMMA / FP8      : {arch['wmma']} / {arch['fp8']}")
    try:
        fp8c = mm.supports_fp8_compute()
    except Exception:
        fp8c = False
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

    # ---- Device / versions ----
    head("Device & versions")
    try:
        dev = mm.get_torch_device()
        props = torch.cuda.get_device_properties(dev)
        L.append(f"  device          : {props.name}")
        L.append(f"  total VRAM      : {_gib(props.total_memory)}")
    except Exception as e:
        L.append(f"  device          : <error: {e}>")
    L.append(f"  torch           : {torch.__version__}")
    L.append(f"  HIP             : {getattr(torch.version, 'hip', None)}  (validator {val.get('HIP_VERSION', '?')})")
    L.append(f"  rocBLAS         : {val.get('ROCBLAS_VERSION', '?')}")
    L.append(f"  hipBLASLt       : {val.get('HIPBLASLT_VERSION', '?')}")
    try:
        import triton
        L.append(f"  triton          : {triton.__version__}")
    except Exception:
        L.append("  triton          : <not importable> (torch.compile inductor unavailable)")

    # ---- Attention ----
    head("Attention backend")
    flash = mm.flash_attention_enabled()
    sage = mm.sage_attention_enabled()
    pyt = mm.pytorch_attention_enabled()
    active = ("sage" if sage else "flash" if flash else "pytorch" if pyt else
              "split" if args.use_split_cross_attention else
              "sub-quadratic" if args.use_quad_cross_attention else "default")
    L.append(f"  active (UNet)   : {active}")
    L.append(f"  flash / sage    : {flash} / {sage}")
    L.append(f"  pytorch sdpa    : unet={pyt}  vae={mm.pytorch_attention_enabled_vae()}")
    L.append(f"  env: AOTRITON_EXPERIMENTAL={env('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL','<unset>')}  "
             f"FLASH_TRITON_AMD={env('FLASH_ATTENTION_TRITON_AMD_ENABLE','<unset>')}")
    if flash:
        try:
            import flash_attn
            import flash_attn.flash_attn_interface as _fi
            tri = getattr(_fi, "USE_TRITON_ROCM", False)
            L.append(f"  flash-attn      : v{flash_attn.__version__}  backend={'Triton' if tri else 'CK'}")
        except Exception as e:
            warn.append(f"--use-flash-attention set but flash_attn not importable ({e}); ComfyUI would exit(-1).")
        L.append("  masked attn     : flash rejects masks -> masked layers (e.g. text cross-attn) fall "
                 "back to SDPA; the heavy self-attention still uses flash")
    # AOTriton image coverage for THIS torch wheel (gates SDPA flash/efficient on RDNA)
    try:
        img_dir = os.path.join(os.path.dirname(torch.__file__), "lib", "aotriton.images")
        imgs = sorted(d[4:] for d in os.listdir(img_dir) if d.startswith("amd-gfx"))
        L.append(f"  aotriton images : {imgs or '<none>'}")
        a = arch["arch"]
        covered = a != "?" and any(a.startswith(g.rstrip("x")) for g in imgs)
        if not covered and pyt:
            warn.append(f"PyTorch SDPA enabled but no AOTriton image for {a} in this torch wheel - "
                        f"SDPA falls back to the slow math backend.")
        if not covered and flash:
            warn.append(f"No AOTriton image for {a}: masked layers (flash rejects masks, so they fall back "
                        f"to SDPA) hit the slow math backend. Self-attention still uses flash.")
        if not covered and not flash and not sage:
            warn.append(f"No AOTriton image for {a} and no flash/sage - attention is unaccelerated. "
                        f"Install flash-attn or a torch wheel with amd-{a[:-1]}x images.")
    except Exception:
        pass
    if not (flash or sage or pyt):
        warn.append("No optimized attention backend active (no flash/sage/pytorch sdpa).")

    # ---- TunableOp ----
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
        # File present but nothing loaded: a real validator mismatch (re-tune) vs. a valid
        # file not yet read into this session (TunableOp reads the CSV on the first GEMM, so
        # running Status before any generation shows 0 even for a good file).
        if diskfile and nres == 0 and rows > len(val) + 1:
            fvals = _read_file_validators(diskfile)
            mism = [k for k, v in fvals.items() if str(val.get(k, "")) != str(v)]
            base = os.path.basename(diskfile)
            if fvals and not mism:
                warn.append(f"TunableOp file {base} ({rows} rows) is VALID (validators match) but 0 results "
                            f"loaded in this session - TunableOp reads the CSV on the first GEMM. Run one "
                            f"generation, then re-check; if still 0, PYTORCH_TUNABLEOP_FILENAME isn't pointing "
                            f"here (set it in your launcher before ComfyUI starts).")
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
        # Offline-capture backlog (PYTORCH_TUNABLEOP_RECORD_UNTUNED in daily mode).
        if fn:
            base = fn.replace("tunable", "untuned")
            for u in filter(None, [base, base.replace(".csv", "0.csv")]):
                if os.path.isfile(u):
                    L.append(f"  untuned backlog : {_count_lines(u)} shapes missing from the tuned DB "
                             f"({os.path.basename(u)}) - set PYTORCH_TUNABLEOP_TUNING=1 to tune them")
                    break
        if not enabled:
            warn.append("TunableOp disabled - launch with PYTORCH_TUNABLEOP_ENABLED=1 to use it.")
    except Exception as e:
        L.append(f"  <error: {e}>")

    # ---- MIOpen ----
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

    # ---- Precision / allocator ----
    head("Precision & allocator")
    bk = torch.backends.cuda.matmul
    L.append(f"  prefer_hipblaslt env  : {env('TORCH_BLAS_PREFER_HIPBLASLT', '<unset>')}")
    L.append(f"  float32 matmul prec   : {torch.get_float32_matmul_precision()}")
    fp16acc = getattr(bk, 'allow_fp16_accumulation', '<n/a>')
    L.append(f"  fp16 accumulation     : {fp16acc}")
    if fp16acc is True and arch["wmma"]:
        L.append("  note                  : on RDNA WMMA this is throughput-neutral (fp16 and fp32 "
                 "accumulate run at the same rate, unlike NVIDIA); --fast fp16_accumulation only flips "
                 "comfy's fp16-first dtype pick (PRIORITIZE_FP16), which can overflow/noise on some models.")
    L.append(f"  HIP alloc conf        : {env('PYTORCH_HIP_ALLOC_CONF', '<unset>')}")
    if "expandable_segments:True" not in (env("PYTORCH_HIP_ALLOC_CONF") or ""):
        warn.append("expandable_segments:True not set in PYTORCH_HIP_ALLOC_CONF (helps fragmentation/OOM).")

    # ---- VRAM ----
    head("Memory")
    try:
        dev = mm.get_torch_device()
        free_b, total_b = torch.cuda.mem_get_info(dev)
        L.append(f"  free / total    : {_gib(free_b)} / {_gib(total_b)}")
    except Exception as e:
        L.append(f"  <error: {e}>")

    # ---- Optional model ----
    if model is not None:
        head("Model (input)")
        try:
            tck = getattr(model, "model_options", {}).get("torch_compile_kwargs")
            L.append(f"  torch.compile   : {tck if tck else 'not applied'}")
        except Exception:
            pass
        try:
            md = model.model_dtype()
            L.append(f"  dtype           : {md}")
            if md in (torch.float8_e4m3fn, torch.float8_e5m2) and not mm.supports_fp8_compute():
                warn.append("Model weights are fp8 but fp8 compute is gated off - GEMMs run bf16 "
                            "via manual_cast (VRAM saved, no speedup, small dequant tax).")
        except Exception:
            pass

    # ---- Checks ----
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
