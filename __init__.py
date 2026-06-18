"""comfyui_rdna - RDNA2/3/3.5/4 (gfx103x/110x/115x/120x) ROCm performance nodes for ComfyUI.

Arch-aware: defaults adapt to the detected GPU (see rdna_arch.py). Registered via the
V3 ComfyExtension entrypoint.

Layout:
  rdna_arch.py      arch detection + capability table
  rdna_common.py    shared optimize helpers (compile / attention / matmul)
  rdna_loaders.py   generic loaders (Checkpoint, Diffusion Model) + shared loader helpers
  rdna_optimize.py  RDNA Optimize (Model) / (VAE) nodes
  rdna_vae.py       RDNA VAE Decode (Tiled) node
  rdna_status.py    RDNA Status / Verify node
  presets/          one-node model loader presets (SDXL, Anima, Flux, ...)
"""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .presets import PRESET_NODES
from .rdna_loaders import RDNACheckpointLoader, RDNADiffusionModelLoader
from .rdna_optimize import RDNAOptimizeModel, RDNAOptimizeVAE
from .rdna_status import RDNAStatus
from .rdna_vae import RDNAVAEDecodeTiled

# Serve the pack's frontend assets (web/) - currently a CSS tweak that enlarges the node
# input tooltips so the per-gfx-family guidance is readable. Read by core regardless of the
# V3 entrypoint (nodes.py checks hasattr(module, "WEB_DIRECTORY")).
WEB_DIRECTORY = "./web"


class RDNAExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            # optimize / utility
            RDNAOptimizeModel,
            RDNAOptimizeVAE,
            RDNAVAEDecodeTiled,
            RDNAStatus,
            # generic loaders
            RDNACheckpointLoader,
            RDNADiffusionModelLoader,
            # one-node model presets (presets/)
            *PRESET_NODES,
        ]


async def comfy_entrypoint() -> RDNAExtension:
    return RDNAExtension()
