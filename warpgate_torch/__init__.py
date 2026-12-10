"""WarpGate v7.1 -- GPU-native, bit-exact BF16 weight compression for PyTorch.

    import warpgate_torch as wg
    blob = wg.compress(w)                  # w: any-shape torch.bfloat16 CUDA tensor
    w2 = wg.decompress(blob, w.shape)      # torch.equal(w.view(torch.int16), w2.view(torch.int16))
    wg.save_file(state_dict, "model.wgst") # SafeTensors-style container
    sd = wg.load_file("model.wgst", device="cuda")
"""

from .core import (
    build_exp_lut,
    compress,
    cuda_available,
    decompress,
    eb_quantize,
    fused_dot,
    layout,
)
from .serialization import load_file, load_metadata, save_file

__version__ = "7.1.0"

__all__ = [
    "compress", "decompress", "build_exp_lut", "fused_dot", "eb_quantize", "layout",
    "cuda_available", "save_file", "load_file", "load_metadata", "__version__",
]
