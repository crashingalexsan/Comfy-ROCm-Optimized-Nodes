"""comfyui_rdna - ROCm performance nodes for RDNA2/3/3.5/4; defaults follow the detected GPU (rdna_arch.py)."""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .presets import PRESET_NODES
from .rdna_kitchen import setup as _kitchen_setup
from .rdna_loaders import RDNACheckpointLoader, RDNADiffusionModelLoader
from .rdna_optimize import RDNAOptimizeModel, RDNAOptimizeVAE
from .rdna_status import RDNAStatus
from .rdna_vae import RDNAVAEDecodeTiled

# At import so it applies to every workflow, not only ones using an RDNA node.
_kitchen_setup()

# Frontend: larger tooltips and the fp8 compile auto-correct.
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
