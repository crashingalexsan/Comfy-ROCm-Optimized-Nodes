"""One-node loader presets: a model family's stock loaders plus the RDNA optimizations."""
from .anima import RDNAAnimaLoader
from .chroma import RDNAChromaLoader
from .cosmos import RDNACosmosLoader
from .flux import RDNAFluxLoader
from .flux2 import RDNAFlux2Loader
from .hidream import RDNAHiDreamLoader
from .hunyuanvideo import RDNAHunyuanVideoLoader
from .qwen import RDNAQwenImageLoader
from .sd35 import RDNASD35Loader
from .sdxl import RDNASDXLLoader
from .wan import RDNAWanLoader
from .zimage import RDNAZImageLoader

# Registration order (shown in the ComfyUI menu).
PRESET_NODES = [
    RDNASDXLLoader,
    RDNAAnimaLoader,
    RDNAFluxLoader,
    RDNAFlux2Loader,
    RDNAQwenImageLoader,
    RDNASD35Loader,
    RDNAHiDreamLoader,
    RDNAChromaLoader,
    RDNACosmosLoader,
    RDNAWanLoader,
    RDNAZImageLoader,
    RDNAHunyuanVideoLoader,
]
