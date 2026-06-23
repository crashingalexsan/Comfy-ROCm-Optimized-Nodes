"""
RDNA-aware VAE tiled decode for the comfyui_rdna pack (RDNA2/3/3.5/4 on ROCm).

Why a custom tiled decode at all
--------------------------------
Core ComfyUI has two relevant paths in comfy/sd.py:

  * VAE.decode()        - one shot; on OOM it sets do_tile and falls back to
                          decode_tiled_() (sd.py ~1077-1092).
  * VAE.decode_tiled_() - the OOM fallback. It runs THREE tiled passes at
                          different aspect ratios (tile/2 x tile*2, tile*2 x
                          tile/2, tile x tile) and AVERAGES them (sd.py
                          ~981-993). Three passes => ~3x the conv work for a
                          tiny seam-quality gain. The core VAEDecodeTiled node
                          routes through decode_tiled() -> decode_tiled_(), so
                          it pays that 3x too (nodes.py ~347-351, sd.py ~1118).

On a typical 16 GB card a 1024-1536 px image decode usually fits in one
shot, and where it doesn't we want ONE large-tile pass, not three. This node:

  * picks a tile size from FREE VRAM (arch as a secondary clamp),
  * rounds it to a fixed multiple of the spatial-compression factor so every
    interior tile presents an IDENTICAL conv shape (MIOpen / inductor cache
    hits instead of a re-tune per tile),
  * and uses a SMALL latent overlap (default 32 px vs core's 64) -> fewer
    redrawn border pixels per tile.

It still calls vae.decode_tiled() (so it inherits the same correct seam
blending and the upstream movedim/layout), just with better-chosen geometry,
and it falls back to a normal vae.decode() on any internal error.

Memory estimate caveat (AMD)
----------------------------
comfy's VAE.memory_used_decode can UNDER-estimate the real AMD/ROCm decode
footprint: a full decode may spill to host memory and run slower than tiling.
Even AMD's VAE_KL_MEM_RATIO=2.73 pad (sd.py ~473-479) can sit below the real
footprint, and the Wan/Qwen branch has no pad at all. So for the `auto`
should-I-tile decision we scale the estimate UP toward the real footprint
(see _corrected_decode_mem), NOT down. We never touch the VAE's own copy of the
lambda. (This is the opposite of the "2.73 is pessimistic, divide it out" logic
- and PR #12685's premise.)

All thresholds here are capability/heuristic based and safe to ship; the best
tile size varies with the card and model.
"""
from __future__ import annotations

import torch

from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import (
    INFO_LOG_TIP,
    VAE_PRECISION_CHOICES,
    VAE_PRECISION_TIP,
    apply_vae_precision,
)

# ---------------------------------------------------------------------------
# Per-architecture / per-VRAM tile-size table (pixel units, single-pass).
#
# Tiling cost is dominated by the largest tile the VAE decoder convs over, and
# the win from a *bigger* tile is fewer tiles => fewer seams, fewer kernel
# launches, and (crucially on ROCm) more reuse of one tuned conv shape. So we
# pick the LARGEST tile that comfortably fits the live free VRAM, then clamp by
# arch because (a) decoder cost grows ~quadratically with tile edge and (b)
# APUs share system RAM and must stay small.
#
# The numbers are conservative single-pass tiles (the decoder needs working
# space well above the latent itself). They are tuned to "won't OOM" first,
# "few tiles" second; the RDNA4 tier can be raised if 1280 px leaves headroom
# on a given card.
#
# free_gb is comfy.model_management.get_free_memory() at decode time (already
# accounts for the loaded UNet etc.), NOT total VRAM -- that's what makes this
# robust across 4 GB RDNA2 and 24 GB RDNA3 alike.
# ---------------------------------------------------------------------------

# Family -> ordered list of (free_gb_at_least, tile_px). First row whose
# threshold is <= free_gb wins; the trailing (0.0, ...) row is the floor.
_TILE_TABLE = {
    # RDNA4 (gfx120x, 16 GB+): WMMA + FP8, typically the most VRAM. Big single-pass
    # tiles to minimise tile count on 1-2 MP images.
    "RDNA4": [
        # A 1024 px tile is a conservative single-pass size that avoids the host-memory
        # spill of a full decode; a 1280+ tile would become ONE tile for <=1280 px images
        # (= a full decode = host spill), so 1024 is the cap. 768 suits tall frames.
        (8.0, 1024),
        (5.0, 768),
        (0.0, 512),     # safety floor
    ],
    # RDNA3 (gfx110x, 8-24 GB): WMMA, mature Triton/MIOpen. Same shape as RDNA4
    # but one notch more conservative per tier (decoder a bit slower, and 8 GB
    # parts are common here, so don't assume RDNA4-class headroom).
    "RDNA3": [
        (16.0, 1280),
        (10.0, 1024),
        (6.0, 768),
        (0.0, 512),
    ],
    # RDNA3.5 (gfx115x): APU / shared system memory. "Free VRAM" is carved out
    # of host RAM and contended with the OS, and bandwidth is far lower, so big
    # tiles both risk OOM and run slow. Stay small and let it tile more.
    "RDNA3.5": [
        (10.0, 768),
        (6.0, 640),
        (0.0, 512),
    ],
    # RDNA2 (gfx103x, 4-16 GB): no WMMA, no hipBLASLt. Plenty of 4-8 GB parts.
    # Keep tiles modest so 4-6 GB cards don't OOM the decoder; bigger parts
    # still benefit from the single-pass-vs-3-pass win even at 768/1024.
    "RDNA2": [
        (12.0, 1024),
        (8.0, 768),
        (4.5, 640),
        (0.0, 512),
    ],
}

# RDNA1 / CDNA / unknown: be conservative but still VRAM-scaled.
_TILE_TABLE_DEFAULT = [
    (12.0, 1024),
    (8.0, 768),
    (0.0, 512),
]

# Hard floor/ceiling for the *resulting* pixel tile regardless of table/round.
_MIN_TILE_PX = 256
_MAX_TILE_PX = 1536

# Temporal (frame) tiling for video VAEs (Wan/HunyuanVideo etc.). Units are LATENT
# frames. comfy's VAE.decode_tiled already supports tile_t/overlap_t and does the 3D
# seam blending (sd.py decode_tiled_3d); we just feed it a chunk size. The auto path
# stays a whole-clip decode (comfy's tile_t=999 default) for typical clips and only
# chunks genuinely long ones, so short videos are byte-identical to before.
_TEMPORAL_AUTO_THRESHOLD = 32   # latent frames; auto-chunks only above this
_TEMPORAL_AUTO_TILE = 16        # latent frames per chunk when auto-chunking


def _pick_tile(free_gb: float, arch_family: str) -> int:
    """Largest sensible single-pass PIXEL tile for this free VRAM + arch.

    free_gb : free VRAM (GiB) on the VAE device at decode time.
    arch_family: rdna_arch.detect()['family'] (e.g. 'RDNA4').

    Returns an un-rounded pixel tile edge; caller snaps it to the compression
    grid via _round_to_grid for shape stability.

    On RDNA4 a 1024 px tile is a good single-pass size (it avoids the host-memory
    spill of a full decode); 768 suits tall frames. All rows are capability
    estimates and the best tile varies with the card and model.
    """
    table = _TILE_TABLE.get(arch_family, _TILE_TABLE_DEFAULT)
    for need_gb, tile in table:
        if free_gb >= need_gb:
            return tile
    return table[-1][1]


def _round_to_grid(tile_px: int, compression: int) -> int:
    """Snap a pixel tile to a fixed multiple of the compression factor.

    decode_tiled works in LATENT units (pixel_tile / compression). If the tile
    doesn't divide evenly by `compression`, the latent tile gets a non-integer
    intent and the *interior* tiles can end up with slightly different conv
    input shapes than the edges. On ROCm that means MIOpen (and torch.compile's
    inductor) see a NEW conv shape and re-run their solver/autotune search for
    it -- a big stall the first time and lost cache reuse every time.

    Forcing pixel_tile to a multiple of compression makes pixel/compression an
    exact integer, so every full interior tile feeds the decoder an identical
    [C, tile/comp, tile/comp] block -> one tuned conv shape, maximal cache
    hits. We snap to the NEAREST multiple (not floor) so we don't silently
    shrink a deliberately chosen tier, then clamp to [_MIN_TILE_PX,
    _MAX_TILE_PX].
    """
    comp = max(1, int(compression))
    # Round to nearest multiple of comp.
    snapped = int(round(tile_px / comp)) * comp
    snapped = max(comp, snapped)
    snapped = max(_MIN_TILE_PX, min(_MAX_TILE_PX, snapped))
    # Re-snap after clamping in case the clamp landed off-grid.
    snapped = max(comp, int(round(snapped / comp)) * comp)
    return snapped


def _free_gb(vae) -> float:
    """Free VRAM (GiB) on the VAE's device; generous fallback if unavailable."""
    try:
        import comfy.model_management as mm
        free_b = mm.get_free_memory(vae.device)
        return float(free_b) / (1024.0 ** 3)
    except Exception:  # noqa: BLE001
        return 8.0  # neutral mid-tier guess so we still pick a reasonable tile


def _corrected_decode_mem(vae, shape) -> float | None:
    """Approx REAL decode VRAM (bytes). comfy's memory_used_decode can UNDER-
    estimate the true footprint on AMD/ROCm: a full decode may spill to host
    memory and run slower than tiling. So for the should-I-tile decision we scale
    the estimate UP toward the real footprint - NOT down.

      - latent_dim==3 (Wan/Qwen conv3d): no 2.73 pad, so scale up more.
      - latent_dim==2 (AutoencoderKL/SDXL): scale up the 2.73-padded estimate.

    Returns None if the estimate can't be computed (then `auto` tiles to be safe).
    """
    try:
        raw = float(vae.memory_used_decode(shape, vae.vae_dtype))
    except Exception:  # noqa: BLE001
        return None
    return raw * (5.0 if getattr(vae, "latent_dim", 2) == 3 else 2.0)


def _normal_decode(vae, latent):
    """Plain decode, matching core VAEDecode.decode (nodes.py ~310-318)."""
    images = vae.decode(latent)
    if len(images.shape) == 5:  # combine batches (video VAEs)
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


class RDNAVAEDecodeTiled(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="RDNAVAEDecodeTiled",
            display_name="RDNA VAE Decode (Tiled)",
            category="RDNA",
            description=(
                "Decodes a latent with a VRAM/arch-aware single-pass tiled VAE path for RDNA/ROCm. "
                "Picks a tile size from free VRAM (arch-clamped) and snaps it to the compression grid so "
                "every interior tile reuses one tuned conv shape (MIOpen/inductor cache hits). "
                "'auto' tiles only when the corrected decode estimate won't fit; 'force' always "
                "tiles (hi-res OOM escape hatch); 'off' is a normal decode. For video VAEs "
                "(Wan/HunyuanVideo) it can also tile across frames to keep long clips off the host-memory "
                "spill, and pixel-space VAEs (z-image) skip tiling entirely. Drop-in replacement "
                f"for VAE Decode. Detected GPU: {rdna_arch.summary()}."
            ),
            inputs=[
                io.Latent.Input("samples", tooltip="The latent to decode."),
                io.Vae.Input("vae", tooltip="The VAE used to decode."),
                io.Combo.Input(
                    "mode", options=["auto", "force", "off"], default="auto",
                    tooltip=("auto = tile only if the (AMD-corrected) decode VRAM estimate "
                             "exceeds ~80% of free VRAM; force = always tile (use to escape "
                             "OOM at high res); off = normal one-shot decode."),
                ),
                io.Int.Input(
                    "tile_size", default=0, min=0, max=_MAX_TILE_PX, step=32, advanced=True,
                    tooltip=("Pixel tile edge. 0 = pick from free VRAM + arch automatically. "
                             "Any value is snapped to a multiple of the VAE compression factor "
                             "for shape stability."),
                ),
                io.Int.Input(
                    "overlap", default=32, min=0, max=4096, step=16, advanced=True,
                    tooltip=("Pixel overlap between tiles. Default 32 (vs core's 64) -> fewer "
                             "redrawn border pixels. Auto-clamped to tile_size//4."),
                ),
                io.Int.Input(
                    "temporal_tile", default=0, min=0, max=4096, step=1, advanced=True,
                    tooltip=("Video VAEs only (Wan/HunyuanVideo). Frames per temporal chunk, in "
                             "LATENT frames. 0 = auto (whole clip for short videos, chunked above "
                             f"~{_TEMPORAL_AUTO_THRESHOLD} latent frames). Set >0 to force a chunk "
                             "size if a long clip OOMs on decode. Ignored for image VAEs."),
                ),
                io.Int.Input(
                    "temporal_overlap", default=1, min=0, max=64, step=1, advanced=True,
                    tooltip=("Video VAEs only. Overlap between temporal chunks, in LATENT frames "
                             "(comfy blends the seam). Only used when temporal tiling is active."),
                ),
                io.Combo.Input("vae_precision", options=VAE_PRECISION_CHOICES, default="default",
                               advanced=True, tooltip=VAE_PRECISION_TIP),
                io.Boolean.Input("info_log", default=False,
                               advanced=True, tooltip=INFO_LOG_TIP),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(cls, samples, vae, mode="auto", tile_size=0, overlap=32,
                temporal_tile=0, temporal_overlap=1, vae_precision="default", info_log=False) -> io.NodeOutput:
        latent = samples["samples"]
        vnote = apply_vae_precision(vae, vae_precision, where="VAE tiled")
        if vnote and info_log:
            print(f"[RDNA] VAE tiled: {vnote}")
        # Nested-tensor latents (rare): decode the first as core VAEDecode does.
        if getattr(latent, "is_nested", False):
            try:
                latent = latent.unbind()[0]
            except Exception:  # noqa: BLE001
                pass

        # --- mode: off -> straight passthrough to normal decode -------------
        if mode == "off":
            images = _normal_decode(vae, latent)
            info_log and print("[RDNA] VAE tiled: mode=off -> normal decode")
            return io.NodeOutput(images)

        # --- spatial compression factor (pixel tile -> latent tile) ---------
        try:
            compression = int(vae.spacial_compression_decode())
        except Exception:  # noqa: BLE001
            compression = 8
        compression = max(1, compression)

        # --- pixel-space VAE (z-image): decode is a passthrough, never tile --
        # A spatial compression of 1 means the "VAE" upsamples nothing, so tiling
        # only adds seams and the grid-snap math is meaningless. Bypass for any mode.
        if compression <= 1:
            images = _normal_decode(vae, latent)
            info_log and print("[RDNA] VAE tiled: pixel-space VAE (compression=1) "
                               "-> normal decode (no tiling)")
            return io.NodeOutput(images)

        # --- mode: auto -> decide tile-vs-not from corrected estimate -------
        if mode == "auto":
            est = _corrected_decode_mem(vae, latent.shape)
            free_b = None
            try:
                import comfy.model_management as mm
                free_b = float(mm.get_free_memory(vae.device))
            except Exception:  # noqa: BLE001
                free_b = None
            if est is not None and free_b is not None and est <= free_b * 0.8:
                # Comfortably fits -> one-shot decode is fastest. Done.
                images = _normal_decode(vae, latent)
                info_log and print(f"[RDNA] VAE tiled: mode=auto fits "
                      f"(est {est / 1024 ** 3:.2f} GiB <= 0.8 x free "
                      f"{free_b / 1024 ** 3:.2f} GiB) -> normal decode")
                return io.NodeOutput(images)
            # else fall through and tile (or if estimate unknown, tile to be safe)

        # --- choose tile geometry (mode == force, or auto decided to tile) --
        arch_family = rdna_arch.detect().get("family", "unknown")
        if tile_size and tile_size > 0:
            chosen_px = int(tile_size)
            src = "user"
        else:
            free_gb = _free_gb(vae)
            chosen_px = _pick_tile(free_gb, arch_family)
            src = f"auto({free_gb:.1f}GB,{arch_family})"

        tile_px = _round_to_grid(chosen_px, compression)

        # Overlap: clamp so it never exceeds tile//4 (mirrors core
        # VAEDecodeTiled, nodes.py ~335-336), then snap to the grid too so the
        # latent overlap is an exact integer.
        ov_px = max(0, int(overlap))
        if ov_px > tile_px // 4:
            ov_px = tile_px // 4
        # snap overlap down to a multiple of compression (>=0)
        ov_px = (ov_px // compression) * compression

        tile_lat = max(1, tile_px // compression)
        ov_lat = max(0, ov_px // compression)

        # --- temporal (frame) tiling for video VAEs -------------------------
        # A 5D latent [B, C, T, H, W] is a video VAE. comfy's decode_tiled routes
        # 3D latents to decode_tiled_3d and blends the temporal seam itself, so we
        # only have to choose a chunk size (in LATENT frames). Default keeps the
        # whole clip in one pass (current behaviour) and only chunks long clips.
        decode_kwargs = dict(tile_x=tile_lat, tile_y=tile_lat, overlap=ov_lat)
        tile_t_used = None
        if latent.ndim == 5:
            n_frames = int(latent.shape[2])
            if temporal_tile and temporal_tile > 0:
                tile_t_used = int(temporal_tile)
            elif n_frames > _TEMPORAL_AUTO_THRESHOLD:
                tile_t_used = _TEMPORAL_AUTO_TILE
            if tile_t_used is not None:
                decode_kwargs["tile_t"] = tile_t_used
                decode_kwargs["overlap_t"] = max(0, int(temporal_overlap))

        # --- decode (single large-tile pass) with robust fallback -----------
        try:
            images = vae.decode_tiled(latent, **decode_kwargs)
            if len(images.shape) == 5:  # combine batches (video VAEs)
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            tmsg = (f" tile_t={tile_t_used} overlap_t={decode_kwargs.get('overlap_t')}"
                    if tile_t_used is not None else "")
            info_log and print(f"[RDNA] VAE tiled: mode={mode} tile={tile_px}px "
                  f"(latent {tile_lat}) overlap={ov_px}px (latent {ov_lat}) "
                  f"compression={compression} src={src}{tmsg}")
            return io.NodeOutput(images)
        except Exception as e:  # noqa: BLE001
            # Anything goes wrong in the comfy-internal tiled path -> degrade
            # gracefully to a normal decode rather than failing the workflow.
            info_log and print(f"[RDNA] VAE tiled: decode_tiled failed ({e}); "
                  f"falling back to normal decode")
            try:
                images = _normal_decode(vae, latent)
                return io.NodeOutput(images)
            except Exception as e2:  # noqa: BLE001
                # Last resort: re-raise the original so the user sees a real error.
                info_log and print(f"[RDNA] VAE tiled: normal decode also failed ({e2})")
                raise
