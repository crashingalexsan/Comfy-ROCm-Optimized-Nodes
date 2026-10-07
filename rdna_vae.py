"""RDNA-aware VAE decode: tiles only when needed, with tile size picked from free VRAM and arch
and snapped to the compression grid, through core vae.decode_tiled (seam blending unchanged)."""
from __future__ import annotations

import comfy.model_management as mm
from comfy_api.latest import io

from . import rdna_arch
from .rdna_common import (
    INFO_LOG_TIP,
    VAE_PRECISION_CHOICES,
    VAE_PRECISION_TIP,
    apply_vae_precision,
)

# Family -> (free_gb_at_least, tile_px) rows; first match wins, last row is the floor.
_TILE_TABLE = {
    "RDNA4": [  # capped at 1024: a bigger tile covers a whole <=1280 px image (full decode, host spill)
        (8.0, 1024),
        (5.0, 768),
        (0.0, 512),
    ],
    "RDNA3": [
        (16.0, 1280),
        (10.0, 1024),
        (6.0, 768),
        (0.0, 512),
    ],
    "RDNA3.5": [  # APU, shared system memory: keep tiles small
        (10.0, 768),
        (6.0, 640),
        (0.0, 512),
    ],
    "RDNA2": [  # many 4-8 GB parts
        (12.0, 1024),
        (8.0, 768),
        (4.5, 640),
        (0.0, 512),
    ],
}

_TILE_TABLE_DEFAULT = [
    (12.0, 1024),
    (8.0, 768),
    (0.0, 512),
]

_MIN_TILE_PX = 256
_MAX_TILE_PX = 1536

# Video VAEs, in latent frames: whole-clip decode unless the clip is longer than the threshold.
_TEMPORAL_AUTO_THRESHOLD = 32
_TEMPORAL_AUTO_TILE = 16


def _pick_tile(free_gb: float, arch_family: str) -> int:
    table = _TILE_TABLE.get(arch_family, _TILE_TABLE_DEFAULT)
    for need_gb, tile in table:
        if free_gb >= need_gb:
            return tile
    return table[-1][1]


def _round_to_grid(tile_px: int, compression: int) -> int:
    """Snap a pixel tile to the nearest multiple of compression, clamped to [_MIN_TILE_PX, _MAX_TILE_PX],
    so interior tiles share one conv shape (MIOpen/inductor cache reuse)."""
    comp = max(1, int(compression))
    snapped = int(round(tile_px / comp)) * comp
    snapped = max(comp, snapped)
    snapped = max(_MIN_TILE_PX, min(_MAX_TILE_PX, snapped))
    snapped = max(comp, int(round(snapped / comp)) * comp)
    return snapped


def _corrected_decode_mem(vae, shape) -> float:
    """memory_used_decode under-estimates the real ROCm decode footprint (a full decode can spill
    to host memory), so scale it up; conv3d VAEs have no AMD pad, so more."""
    raw = float(vae.memory_used_decode(shape, vae.vae_dtype))
    return raw * (5.0 if vae.latent_dim == 3 else 2.0)


def _normal_decode(vae, latent):
    """Plain decode, matching core VAEDecode.decode."""
    images = vae.decode(latent)
    if len(images.shape) == 5:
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
                "VAE Decode that tiles only when needed, with a tile size from free VRAM and GPU arch "
                "snapped to the compression grid. Video VAEs can also tile across frames; pixel-space "
                f"and audio VAEs decode normally. Detected GPU: {rdna_arch.summary()}."
            ),
            inputs=[
                io.Latent.Input("samples", tooltip="The latent to decode."),
                io.Vae.Input("vae", tooltip="The VAE used to decode."),
                io.Combo.Input(
                    "mode", options=["auto", "force", "off"], default="auto",
                    tooltip="auto: tile only if the decode won't fit; force: always tile; off: normal decode.",
                ),
                io.Int.Input(
                    "tile_size", default=0, min=0, max=_MAX_TILE_PX, step=32, advanced=True,
                    tooltip="Pixel tile edge; 0 = auto.",
                ),
                io.Int.Input(
                    "overlap", default=32, min=0, max=4096, step=16, advanced=True,
                    tooltip="Pixel overlap between tiles, clamped to tile_size/4.",
                ),
                io.Int.Input(
                    "temporal_tile", default=0, min=0, max=4096, step=1, advanced=True,
                    tooltip=("Video VAEs: latent frames per chunk. 0 = auto (chunks clips over "
                             f"{_TEMPORAL_AUTO_THRESHOLD} latent frames)."),
                ),
                io.Int.Input(
                    "temporal_overlap", default=1, min=0, max=64, step=1, advanced=True,
                    tooltip="Video VAEs: latent-frame overlap between chunks.",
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
        vnote = apply_vae_precision(vae, vae_precision)
        if vnote and info_log:
            print(f"[RDNA] VAE tiled: {vnote}")
        if latent.is_nested:
            latent = latent.unbind()[0]

        if mode == "off":
            images = _normal_decode(vae, latent)
            if info_log:
                print("[RDNA] VAE tiled: mode=off -> normal decode")
            return io.NodeOutput(images)

        compression = int(vae.spacial_compression_decode())
        if compression <= 1 or latent.ndim == 3 or vae.extra_1d_channel is not None:
            images = _normal_decode(vae, latent)
            if info_log:
                print("[RDNA] VAE tiled: pixel-space or 1D VAE -> normal decode")
            return io.NodeOutput(images)

        free_b = mm.get_free_memory(vae.device)
        if mode == "auto":
            est = _corrected_decode_mem(vae, latent.shape)
            if est <= free_b * 0.8:
                images = _normal_decode(vae, latent)
                if info_log:
                    print(f"[RDNA] VAE tiled: mode=auto fits (est {est / 1024 ** 3:.2f} GiB <= 0.8 x free "
                          f"{free_b / 1024 ** 3:.2f} GiB) -> normal decode")
                return io.NodeOutput(images)

        arch_family = rdna_arch.detect()["family"]
        if tile_size > 0:
            chosen_px = tile_size
            src = "user"
        else:
            free_gb = free_b / 1024 ** 3
            chosen_px = _pick_tile(free_gb, arch_family)
            src = f"auto({free_gb:.1f}GB,{arch_family})"

        tile_px = _round_to_grid(chosen_px, compression)

        ov_px = min(max(0, int(overlap)), tile_px // 4)
        ov_px = (ov_px // compression) * compression

        tile_lat = max(1, tile_px // compression)
        ov_lat = max(0, ov_px // compression)

        decode_kwargs = dict(tile_x=tile_lat, tile_y=tile_lat, overlap=ov_lat)
        tile_t_used = None
        if latent.ndim == 5:
            n_frames = int(latent.shape[2])
            if temporal_tile > 0:
                tile_t_used = int(temporal_tile)
            elif n_frames > _TEMPORAL_AUTO_THRESHOLD:
                tile_t_used = _TEMPORAL_AUTO_TILE
            if tile_t_used is not None:
                decode_kwargs["tile_t"] = tile_t_used
                decode_kwargs["overlap_t"] = int(temporal_overlap)

        images = vae.decode_tiled(latent, **decode_kwargs)
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        if info_log:
            tmsg = (f" tile_t={tile_t_used} overlap_t={decode_kwargs.get('overlap_t')}"
                    if tile_t_used is not None else "")
            print(f"[RDNA] VAE tiled: mode={mode} tile={tile_px}px (latent {tile_lat}) overlap={ov_px}px "
                  f"(latent {ov_lat}) compression={compression} src={src}{tmsg}")
        return io.NodeOutput(images)
