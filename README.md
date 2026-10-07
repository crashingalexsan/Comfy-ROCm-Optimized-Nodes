# comfyui_rdna

Arch-aware performance and verification nodes for **AMD RDNA GPUs on ROCm** —
RDNA2 (`gfx103x`), RDNA3 (`gfx110x`), RDNA3.5 (`gfx115x`), RDNA4 (`gfx120x`).

The pack reads your GPU's `gcnArchName` at load and adapts every default to it
(`torch.compile` backend, attention, hipBLASLt preference, fp8). It also ships one-node
loader presets for the common model families and a tiled VAE decode that avoids the
host-memory spill of a full decode. Defaults are capability-based per detected
architecture and can be adjusted per workflow.

## Install

1. Drop this folder into `ComfyUI/custom_nodes/` and restart ComfyUI. Nodes appear under the
   **RDNA** category.
2. Optional accelerators: from this folder run `pip install -r requirements.txt`. It installs the
   RDNA4 SageAttention build (a drop-in `sageattention` wheel with prebuilt gfx1200/gfx1201 kernels,
   Python 3.10+, Windows + Linux, no Triton needed; experimental) and `triton-windows` for
   `torch.compile`.
3. **Launch without `--enable-dynamic-vram`** — the `comfy_aimdo` VBAR allocator (experimental)
   segfaults and slows `torch.compile` on this stack. Recommended flags: `--use-sage-attention` on
   RDNA4 (other GPUs keep PyTorch SDPA), plus `--bf16-vae` and
   `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`.

## Arch awareness

| family | gfx | WMMA | FP8 | hipBLASLt | default `compile` |
|---|---|---|---|---|---|
| RDNA2 | 1030–1036 | no | no | unsupported | **off** |
| RDNA3 | 1100–1103 | yes | no | opt-in (not default) | **inductor** |
| RDNA3.5 | 1150–1153 | yes | no | opt-in (can fall back) | **inductor** |
| RDNA4 | 1200/1201 | yes | **yes** | **default** | **inductor** |

hipBLASLt status mirrors PyTorch's arch lists; on **RDNA2** forcing it warns and silently falls back
to rocBLAS. **RDNA Status / Verify** shows the detected arch and any silent fallbacks.

## Optimizations by RDNA family

How the arch-adaptive node defaults resolve per family; all are overridable per node.

| family (gfx) | `torch.compile` | attention | fp8 `weight_dtype` |
|---|---|---|---|
| RDNA2 (`gfx103x`) | **off** — Triton spotty | pytorch (SDPA) | VRAM-only cast |
| RDNA3 (`gfx110x`) | **inductor** | pytorch (SDPA) | VRAM-only cast; `_fast` ≡ `_e4m3fn` |
| RDNA3.5 (`gfx115x`) | **inductor** | pytorch (SDPA) | VRAM-only cast; `_fast` ≡ `_e4m3fn` |
| RDNA4 (`gfx120x`) | **inductor** | **sage** (RDNA4 build) | fp8 matmul (`_scaled_mm`) |

- **`compile`** is `inductor` only where there are WMMA matrix cores (RDNA3/3.5/4); picking any fp8
  `weight_dtype` then auto-corrects it to `inductor (max-autotune-no-cudagraphs)`, since the cudagraph
  compile modes break on the expanded fp8 graph.
- **fp8** native *matmul* is RDNA4-only; elsewhere the `fp8_*` dtypes are a VRAM-only weight cast
  (stored fp8, upcast to bf16/fp16 to run), so `fp8_e4m3fn_fast` ≡ `fp8_e4m3fn` there.
- On RDNA4, comfy-kitchen's fp8 GEMMs are routed to hipBLASLt (native fp8, faster on MLP-shaped GEMMs,
  TunableOp-tunable) instead of kitchen's WMMA kernel.

## Recommended environment variables (per arch family)

These are read at library **init**, so set them in your launcher script *before* ComfyUI
starts — they can't be changed effectively at runtime. Values are daily-mode; `—` = leave unset, `←` =
same as the cell to its left. *Tune mode* additionally sets `PYTORCH_TUNABLEOP_TUNING=1`,
`MIOPEN_FIND_ENFORCE=3`, `MIOPEN_SEARCH_CUTOFF=1` and the naive-solver disables.

| variable | RDNA2 | RDNA3 | RDNA3.5 | RDNA4 |
|---|:---:|:---:|:---:|:---:|
| **hipBLASLt / rocBLAS** | | | | |
| `TORCH_BLAS_PREFER_HIPBLASLT` | — | — | — | `1` |
| **ComfyUI** | | | | |
| `COMFYUI_ENABLE_MIOPEN` | — | `1` | `1` | `1` |
| **MIOpen** | | | | |
| `MIOPEN_FIND_MODE` | — | `2` | `2` | `2` |
| `PYTORCH_MIOPEN_SUGGEST_NHWC` | — | `1` | `1` | `1` |
| **TunableOp** | | | | |
| `PYTORCH_TUNABLEOP_ENABLED` | `1` | `1` | `1` | `1` |
| `PYTORCH_TUNABLEOP_TUNING` | `0` | `0` | `0` | `0` |
| `PYTORCH_TUNABLEOP_FILENAME` | `models/tunable/<gfx>/tunable.csv` | ← | ← | ← |
| **ROCm / attention / allocator** | | | | |
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` | `1` | `1` | `1` | `1` |
| `PYTORCH_HIP_ALLOC_CONF` | `expandable_segments:True,garbage_collection_threshold:0.8` | ← | ← | ← |
| `TORCHINDUCTOR_FX_GRAPH_CACHE` | — | `1` | `1` | `1` |

Why the per-arch differences:

- **`TORCH_BLAS_PREFER_HIPBLASLT`** — set only where hipBLASLt is the default GEMM backend (RDNA4); on
  RDNA3/3.5 rocBLAS stays the default, and on RDNA2 hipBLASLt is unsupported.
- **`COMFYUI_ENABLE_MIOPEN` + MIOpen knobs** — ComfyUI force-disables MIOpen conv on RDNA2 and older, so
  those are moot there. On RDNA3+ keep MIOpen on with `FIND_MODE=2` (daily FAST — never a mid-generation
  solver-search stall; tune mode uses `3`).
- **`PYTORCH_TUNABLEOP_FILENAME`** — a per-arch path (`<gfx>` = `gfx1201`, `gfx1100`, …) so different cards
  never collide or get a foreign-arch file silently ignored by the validator.
- **`TORCHINDUCTOR_FX_GRAPH_CACHE`** — only meaningful where `torch.compile` runs (the WMMA arches).

## Nodes

| Node | Purpose |
|------|---------|
| **RDNA Status / Verify** | Reports detected arch + capabilities, library versions, active attention backend, TunableOp rows, MIOpen DBs, precision, VRAM — with `WARN:` lines for silent fallbacks (BLAS override, AOTriton image coverage, validator drift, MIOpen state). |
| **RDNA Optimize (Model)** | `torch.compile` + channels_last + matmul precision + per-model attention backend select, on any MODEL. Insert between loader and sampler. |
| **RDNA Optimize (VAE)** | Experimental channels_last / compile for a VAE. |
| **RDNA VAE Decode (Tiled)** | VRAM/arch-aware single-pass tiled decode that avoids the host-memory spill of a full decode. Drop-in for VAE Decode. |
| **RDNA Load Checkpoint** | Generic — any unified checkpoint (SD1.5 / SDXL / SD3 / Pony / Illustrious / …) → MODEL, CLIP, VAE (+ weight/compute dtype: fp16 / bf16 / fp32 / fp8 weight-cast). |
| **RDNA Load Diffusion Model** | Generic — any UNet/DiT from `diffusion_models` → MODEL (+ weight/compute dtype: fp8 / fp8-fast / fp16 / bf16 / fp32). Pair with stock CLIP/VAE loaders. |
| **RDNA SDXL Loader** | Preset: SDXL/Pony/Illustrious checkpoint + clip-skip (−2 anime default) + weight/compute dtype. |
| **RDNA Anima Loader** | Preset: waiANIMA UNet + Qwen3 CLIP + Qwen VAE; `token_bucket` (default 64, 0 = off) pads prompts so text-encoder shapes stay a finite set for TunableOp / MIOpen / `torch.compile`. |
| **RDNA Flux Loader** | Preset: Flux.1 Dev + dual CLIP (t5xxl+clip_l) + ae VAE. |
| **RDNA Flux.2 Loader** | Preset: Flux.2 Dev + single Flux.2 CLIP + VAE. |
| **RDNA Qwen-Image Loader** | Preset: Qwen-Image UNet + Qwen CLIP + Qwen VAE. |
| **RDNA SD3.5 Loader** | Preset: SD3.5 MMDiT + triple CLIP (clip_g+clip_l+t5xxl) + VAE. |
| **RDNA HiDream Loader** | Preset: HiDream-I1 DiT + quad CLIP (clip-l + clip-g + t5xxl + llama) + VAE. |
| **RDNA Chroma Loader** | Preset: Chroma DiT + single t5xxl CLIP (no clip-l) + Flux VAE. |
| **RDNA Cosmos Loader** | Preset: Cosmos Predict2 image/video DiT + old-t5xxl CLIP + Cosmos VAE. |
| **RDNA Wan 2.2 Loader** | Preset: Wan 2.2 video — dual UNet (high/low-noise) → two MODEL outputs + umt5 CLIP + Wan VAE. |
| **RDNA Z-Image Loader** | Preset: Z-Image (Base + Turbo) + Lumina2 CLIP + ae VAE. |
| **RDNA HunyuanVideo Loader** | Preset: HunyuanVideo UNet + dual CLIP (llava-llama3 + clip_l) + VAE. |

**Loaders & presets.** Generic loaders cover any model; the presets are one-node loaders with
pre-optimized RDNA defaults wired for each family. Use **RDNA Load Checkpoint** for unified
checkpoints and **RDNA Load Diffusion Model** + stock CLIP/VAE for anything else. Video presets
(Wan, HunyuanVideo) default `compile` off because variable frame counts trigger recompiles.

**Attention select** (on Optimize Model and every loader) forces the attention backend for that
model only, via comfy's per-model `optimized_attention_override` — no relaunch needed. Choices:
`default` (keeps the launch-time `--use-*-attention` global), `pytorch`, `sage`, `sub-quadratic`,
`split`. `sage` falls back to the launch default when `sageattention` isn't installed.

**Environment variables.** `COMFY_ANIMA_TOKEN_BUCKET=<n>` sets the Anima token bucket for core
`CLIPLoader`-based Anima workflows (the RDNA Anima Loader's `token_bucket` input overrides it; unset or
0 = off). `RDNA_KEEP_KITCHEN_FP8_GEMM=1` keeps comfy-kitchen's own fp8 GEMM kernel on RDNA4.

**`info_log`** — every node has an advanced `info_log` boolean (default off) that toggles its own
`[RDNA] …` console output. Turn it on to see what a node compiled/loaded/optimized.

## Performance guidance

- **`torch.compile`** (`inductor`) is the biggest model-side lever on WMMA arches — large gains on
  newer/heavier models, less on simpler UNets like SDXL. It requires
  launching **without** `--enable-dynamic-vram`.
- **fp8 compute (RDNA4):** ComfyUI auto-enables fp8 compute on gfx1200/1201, so no flag is needed.
  `fp8_e4m3fn_fast` engages fp8 `_scaled_mm` (plain `fp8_e4m3fn` is a VRAM-only cast with bf16
  compute). It can speed up large DiT GEMMs, tends to lose on small SDXL-sized linears, and is lossy, so
  it is opt-in: the presets default to `default` except **HunyuanVideo** (13B, needs fp8 to fit).
  **Qwen-Image** and **Wan** stock checkpoints are already *scaled* fp8, which comfy runs with the baked
  scales; forcing `fp8_e4m3fn_fast` there discards them. **RDNA Status** shows the live `fp8 compute`
  state.
- **Compute precision:** `weight_dtype` also forces the model *compute* dtype through comfy's
  `model_options['dtype']`, overriding comfy's order-based auto-pick for that model. Use `fp16`/`bf16` to
  override it, or `fp32` to debug NaNs (slow, VRAM-heavy; `fp16` on a bf16-trained DiT can overflow).
  The unified-checkpoint loaders (**RDNA Load Checkpoint**, **RDNA SDXL Loader**) omit
  `fp8_e4m3fn_fast`, since comfy's checkpoint path can't enable fp8 matmul there.
- **Attention:** on RDNA4, `sage` with the RDNA4 SageAttention build measured 1.2-1.9x faster attention
  than SDPA from ~1024 kv tokens on Flux, Qwen-Image, Wan and HunyuanVideo; SDXL is roughly a tie. It is
  quantized (int8 QK / fp8 PV, cosine ~0.999), and small or masked calls fall back to SDPA. Other GPUs
  use `pytorch` (SDPA).
- **VAE decode:** keep `--bf16-vae`, and route decode through **RDNA VAE Decode (Tiled)** to avoid the
  host-memory spill of a full decode. `vae_precision` (on the VAE nodes and every loader that outputs a
  VAE) sets the VAE run dtype: `default` keeps comfy's pick (honors `--bf16-vae`), `fp32` fixes VAEs that
  NaN or show artifacts; a dtype the VAE doesn't support is ignored.
- **GEMM/conv tuning** (hipBLASLt/TunableOp + MIOpen) is configured at launch, not by a node. The
  KSampler needs nothing added: comfy already batches cond+uncond into one model call and skips
  uncond at cfg = 1, so sampling speed comes from the model node + the launch-time tuning.

## Verify

Drop **RDNA Status / Verify** into any workflow and run it. It prints your detected arch and a
green `OK` when the expected performance paths are engaged, or `WARN:` lines for silent fallbacks
(BLAS backend overrides, missing AOTriton images, TunableOp/MIOpen mismatches).

## Acknowledgments

This pack builds on the work of others. Implementations and defaults here are independent and
arch-tuned for RDNA; the credits below cover the ideas and wiring drawn on.

- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** — the framework these nodes extend. The
  loader presets derive their wiring (CLIP types, VAE, dtype) from ComfyUI's example workflows, and
  the nodes build on its V3 API, `set_torch_compile_wrapper`, tiled `VAE.decode_tiled`, and the
  `optimized_attention_override` path.
- **[`iGavroche/rocm-ninodes`](https://github.com/iGavroche/rocm-ninodes)** — an AMD/ROCm ComfyUI
  node pack (primarily tuned for gfx1151 / Strix Halo) whose VAE work informed two ideas in **RDNA
  VAE Decode (Tiled)**: temporal (frame) tiling for video VAEs, so long Wan/HunyuanVideo clips tile
  across frames instead of spilling the whole sequence to host memory (here via ComfyUI's native
  `decode_tiled` temporal support); and a pixel-space passthrough that skips tiling for pixel-space
  VAEs (e.g. z-image), where the decode is a passthrough and tiling only adds seams.
- **[SageAttention](https://github.com/thu-ml/SageAttention)** — the quantized attention behind the
  `sage` backend; [RDNA4-SageAttention](https://github.com/crashingalexsan/RDNA4-SageAttention) is the
  RDNA4 build used here.
