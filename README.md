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
2. Make sure **flash-attn**, **Triton**, and **SageAttention** are already installed in your
   environment.
3. **Launch without `--enable-dynamic-vram`** — the `comfy_aimdo` VBAR allocator (experimental)
   segfaults and slows `torch.compile` on this stack. Recommended perf flags: `--use-flash-attention
   --fast fp16_accumulation --bf16-vae`, with `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`.
   (On RDNA, `--fast fp16_accumulation` is an fp16-first *dtype* choice, not a GEMM speedup — see
   Performance notes below.)

## Arch awareness

| family | gfx | WMMA | FP8 | hipBLASLt | default `compile` |
|---|---|---|---|---|---|
| RDNA2 | 1030–1036 | no | no | unsupported | **off** |
| RDNA3 | 1100–1103 | yes | no | opt-in (not default) | **inductor** |
| RDNA3.5 | 1150–1153 | yes | no | opt-in (can fall back) | **inductor** |
| RDNA4 | 1200/1201 | yes | **yes** | **default** | **inductor** |

hipBLASLt status mirrors PyTorch's arch lists: only **RDNA4 + CDNA** default to hipBLASLt,
**RDNA3/3.5** are opt-in (rocBLAS stays the default), and on **RDNA2** forcing it warns and
silently falls back to rocBLAS. `compile` defaults to `inductor` where there are WMMA matrix
cores, and `off` on RDNA2/older where Triton support is spottier. Drop in **RDNA Status / Verify**
to see your detected arch and any silent fallbacks.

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
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | `FALSE` | `TRUE` | `TRUE` | `FALSE` |
| `TORCHINDUCTOR_FX_GRAPH_CACHE` | — | `1` | `1` | `1` |

Why the per-arch differences:

- **`TORCH_BLAS_PREFER_HIPBLASLT`** — hipBLASLt is the *default* GEMM backend only on RDNA4 (and CDNA);
  on RDNA3/3.5 it's opt-in (rocBLAS stays the default) and on RDNA2 it's unsupported, so leave it unset
  there to avoid a silent rocBLAS override.
- **`COMFYUI_ENABLE_MIOPEN` + MIOpen knobs** — ComfyUI force-disables MIOpen conv on RDNA2 and older, so
  those are moot there. On RDNA3+ keep MIOpen on with `FIND_MODE=2` (daily FAST — never a mid-generation
  solver-search stall; tune mode uses `3`).
- **`FLASH_ATTENTION_TRITON_AMD_ENABLE`** — RDNA4 uses the flash-attn **CK** path (`FALSE`); RDNA3/3.5 use
  the **Triton** flash path (`TRUE`), since their torch wheels usually ship no AOTriton image.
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
| **RDNA Load Checkpoint** | Generic — any unified checkpoint (SD1.5 / SDXL / SD3 / Pony / Illustrious / …) → MODEL, CLIP, VAE. |
| **RDNA Load Diffusion Model** | Generic — any UNet/DiT from `diffusion_models` → MODEL (+ weight/compute dtype: fp8 / fp16 / bf16 / fp32). Pair with stock CLIP/VAE loaders. |
| **RDNA SDXL Loader** | Preset: SDXL/Pony/Illustrious checkpoint + clip-skip (−2 anime default). |
| **RDNA Anima Loader** | Preset: waiANIMA UNet + Qwen3 CLIP + Qwen VAE. |
| **RDNA Flux Loader** | Preset: Flux.1 Dev + dual CLIP (t5xxl+clip_l) + ae VAE; fp8-fast default. |
| **RDNA Flux.2 Loader** | Preset: Flux.2 Dev + single Flux.2 CLIP + VAE; fp8-fast default. |
| **RDNA Qwen-Image Loader** | Preset: Qwen-Image UNet + Qwen CLIP + Qwen VAE. |
| **RDNA SD3.5 Loader** | Preset: SD3.5 MMDiT + triple CLIP (clip_g+clip_l+t5xxl) + VAE. |
| **RDNA Wan 2.2 Loader** | Preset: Wan 2.2 video — dual UNet (high/low-noise) → two MODEL outputs + umt5 CLIP + Wan VAE. |
| **RDNA Z-Image Loader** | Preset: Z-Image (Base + Turbo) + Lumina2 CLIP + ae VAE. |
| **RDNA HunyuanVideo Loader** | Preset: HunyuanVideo UNet + dual CLIP (llava-llama3 + clip_l) + VAE. |

**Loaders & presets.** Generic loaders cover any model; the presets are one-node loaders with
pre-optimized RDNA defaults wired for each family. Use **RDNA Load Checkpoint** for unified
checkpoints and **RDNA Load Diffusion Model** + stock CLIP/VAE for anything else. Video presets
(Wan, HunyuanVideo) default `compile` off because variable frame counts trigger recompiles.

**Attention select** (on Optimize Model and every loader) forces the attention backend for that
model only, via comfy's per-model `optimized_attention_override` — no relaunch needed. `default`
keeps the launch-time `--use-*-attention` global.

**`info_log`** — every node has an advanced `info_log` boolean (default off) that toggles its own
`[RDNA] …` console output. Turn it on to see what a node compiled/loaded/optimized.

## Performance guidance

- **`torch.compile`** (`inductor`) is the biggest model-side lever on WMMA arches — large gains on
  newer/heavier models, less on simpler UNets like SDXL. It requires
  launching **without** `--enable-dynamic-vram`.
- **fp8 compute (RDNA4):** RDNA4 has native fp8 matrix cores, and **ComfyUI auto-enables fp8 compute
  on gfx1200/1201** (torch ≥ 2.7, ROCm ≥ 6.4 → it sets `SUPPORT_FP8_OPS`), so no flag is needed. The
  lever is the loader `weight_dtype`: **`fp8_e4m3fn_fast`** engages fp8 `_scaled_mm` (plain
  `fp8_e4m3fn` is VRAM-only / bf16 compute). On RDNA4 it can speed up large DiT GEMMs but tends to
  **lose on small (SDXL-sized) linears** (per-call quant overhead outweighs the matmul saving), and it
  is lossy. **`fp8_e4m3fn_fast` is opt-in, not the default** — it ⚠️ **hangs when combined with
  `torch.compile`** on ROCm (inductor stalls tracing the fp8 `QuantizedTensor`), and bf16+compile
  generally beats fp8-eager anyway, since compile is the bigger lever and the two can't stack. So the
  **image DiT presets default to `default`** (comfy auto-picks fp16/bf16, which `--fast fp16_accumulation`
  already makes fp16-first) so compile works out of the box; pick `fp8_e4m3fn_fast` **with compile off**
  when you're VRAM-bound (large DiTs on ≤16 GB).
  **HunyuanVideo keeps `fp8_e4m3fn_fast`** (its compile already defaults off, and a 13B video model
  needs fp8 to fit). **Qwen-Image and Wan keep `default`**: their stock checkpoints are *scaled* fp8,
  which comfy runs as mixed/quant ops with the baked scales (fast + accurate) — forcing naive
  `fp8_e4m3fn_fast` there only discards the scales. **RDNA Status** shows the live `fp8 compute` state.
- **Compute precision (fp16 / bf16 / fp32):** the loaders' `weight_dtype` also forces the UNet *compute*
  dtype, not only an fp8 cast — it goes through comfy's `model_options['dtype']`, which comfy honors
  directly (`sd.py:1853`/`1997`) over its own auto-pick. On AMD that auto-pick is order-based and is
  *already* fp16-first when you launch with `--fast fp16_accumulation`. Note that on RDNA WMMA that flag
  is **throughput-neutral** — fp16 and fp32 accumulate run at the same rate (unlike NVIDIA consumer
  tensor cores, where fp32-accumulate is half-rate). Its only effect here is flipping comfy's
  `PRIORITIZE_FP16` (fp16 picked over bf16 as the compute dtype) — a dtype choice, not a GEMM speedup,
  and one that can overflow/noise on some models. So this is an **opt-in per-model override**, not a
  default change: force `fp16`/`bf16` to override comfy's choice for one model, or `fp32` to debug NaNs.
  Caveats: forcing `fp16` on a bf16-trained DiT can overflow/NaN, and `fp32` is slow and VRAM-heavy.
  Leave `default` unless you need to override.
- **Attention:** `flash` is a good default for image models. SageAttention targets very long
  sequences (≫ 4096 tokens) and is lossy (quantized), so it isn't worth enabling for typical image
  models; switch per-model with the `attention` input if you want to compare options.
- **VAE decode:** keep `--bf16-vae`, and route decode through **RDNA VAE Decode (Tiled)** to avoid the
  host-memory spill of a full decode (which can be slower than tiling on limited-VRAM cards).
- **GEMM/conv tuning** (hipBLASLt/TunableOp + MIOpen) is configured at launch, not by a node. The
  KSampler needs nothing added: comfy already batches cond+uncond into one model call and skips
  uncond at cfg = 1, so sampling speed comes from the model node + the launch-time tuning.

## Verify

Drop **RDNA Status / Verify** into any workflow and run it. It prints your detected arch and a
green `OK` when the expected performance paths are engaged, or `WARN:` lines for silent fallbacks
(BLAS backend overrides, missing AOTriton images, TunableOp/MIOpen mismatches). Restart ComfyUI
after editing the pack.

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
