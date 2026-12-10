"""Build & install:  pip install --no-build-isolation .

--no-build-isolation makes the build use your installed torch (and its CUDA version) instead of
downloading a fresh one into an isolated environment. Set TORCH_CUDA_ARCH_LIST to pick GPU
architectures, e.g. TORCH_CUDA_ARCH_LIST="7.5" for a T4 or "7.5;8.0;8.6;8.9;9.0" for a fat build.
"""

import os

from setuptools import find_packages, setup

try:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch must be installed before building warpgate_torch "
                     "(pip install --no-build-isolation .)") from exc

ROOT = os.path.dirname(os.path.abspath(__file__))

ext = CUDAExtension(
    name="warpgate_torch._C",
    sources=["csrc/warpgate_kernels.cu", "csrc/warpgate_torch.cpp"],
    include_dirs=[os.path.join(ROOT, "include"), os.path.join(ROOT, "csrc")],
    # No -std flag: BuildExtension selects the C++ standard that the installed torch headers need
    # (C++17 for older releases, C++20 for recent ones); forcing one breaks the other.
    extra_compile_args={
        "cxx": ["-O3"] if os.name != "nt" else ["/O2"],
        "nvcc": ["-O3", "-lineinfo", "--expt-relaxed-constexpr"],
    },
)

setup(
    name="warpgate-torch",
    version="7.1.0",
    description="WarpGate v7.1: GPU-native bit-exact BF16 weight compression for PyTorch",
    packages=find_packages(include=["warpgate_torch", "warpgate_torch.*"]),
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.8",
    install_requires=["torch>=1.13", "numpy"],
    extras_require={"test": ["safetensors", "huggingface_hub"]},
)
