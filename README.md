# WarpGate (`warpgate_torch`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25028513.svg)](https://doi.org/10.5281/zenodo.25028513)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](LICENSE)
[![Commercial License](https://img.shields.io/badge/License-Commercial-green.svg)](COMMERCIAL-LICENSE.md)
[![CUDA](https://img.shields.io/badge/CUDA-12.x%20%7C%20Hopper%20%2F%20Ampere-76B900.svg)]()

**Calibration-free, vectorized CUDA weight compression for high-throughput BF16/FP32 inference and floating-point telemetry.**

WarpGate exploits the skewed exponent distribution of trained neural network weights and floating-point scientific tensors via a shared-memory top-15 exponent lookup table (LUT) and 64-byte aligned binary framing (`.wgst`). Unlike INT4/AWQ/GPTQ quantization, WarpGate requires **zero calibration datasets**, preserves **full 8-bit IEEE-754 exponent dynamic range**, and decodes faster than `torch.copy_` on Hopper HBM.

---

## Key Benchmarks (NVIDIA H100 PCIe 80 GB)

### 1. Sustained HBM Memory Bandwidth (`8192 × 8192` BF16 Tensor, 200 Iterations)

| Kernel / Operation | Throughput (GB/s) | Relative to `torch.copy_` |
| :--- | ---: | ---: |
| PyTorch Native Device Copy (`torch.copy_`) | 893.28 GB/s | 1.000× (Baseline) |
| WarpGate Compression (`wg71_compress`) | 529.87 GB/s | 0.593× (One-time encode) |
| **WarpGate Decompression (`wg71_decompress`)** | **929.54 GB/s** | **1.041× (+4.1% faster)** |

### 2. End-to-End Footprint & Accuracy on `Qwen/Qwen2.5-7B-Instruct`

| Evaluation Metric | BF16 Baseline | `wg71` (Lossless) | `wg71-eb4` (4-bit drop) | Delta / Ratio |
| :--- | ---: | ---: | ---: | ---: |
| **Linear Weights Size (GB)** | 13.051 GB | 9.797 GB | **6.535 GB** | **1.997× (-50.0%)** |
| **Compression Ratio** | 1.000× | **1.332×** | **1.997×** | Calibration-free |
| **Strict Pydantic JSON Pass** | 25/25 (100%) | 25/25 (100%) | **25/25 (100%)** | 0.00% loss |
| **Mean First-Token KL Drift** | 0.000000 | 0.000000 | **0.000483** | Negligible shift |
| **GSM8K (0-Shot Flexible)** | 55.27% | 55.27% | **57.54%** | +2.27% |
| **IFEval (Prompt Strict)** | 72.27% | 72.27% | **73.94%** | +1.67% |
| **IFEval (Instruction Strict)** | 79.74% | 79.74% | **81.41%** | +1.67% |

---

## Installation

```bash
git clone https://github.com/warpgate-systems/warpgate.git
cd warpgate
pip install --no-build-isolation -e .
```

## Quickstart

```python
import torch
import warpgate_torch

# Create a BF16 weight tensor on CUDA
weights = torch.randn((8192, 8192), dtype=torch.bfloat16, device="cuda") * 0.02

# 1. Bit-exact lossless compression (wg71 -> ~1.332x)
compressed_lossless = warpgate_torch.compress(weights, drop_bits=0)
restored_exact = warpgate_torch.decompress(compressed_lossless)
assert torch.equal(weights, restored_exact)

# 2. Calibration-free error-bounded compression (wg71-eb4 -> ~1.997x)
compressed_eb4 = warpgate_torch.compress(weights, drop_bits=4)
restored_eb4 = warpgate_torch.decompress(compressed_eb4)
```

---

## Licensing & Commercial Use

* **Open Source (`AGPL-3.0`):** Free to use, study, and modify under the [GNU Affero General Public License v3.0](LICENSE). If you run WarpGate over a network (e.g., hosted LLM inference API, cloud service, or SaaS), AGPL-3.0 requires releasing the complete corresponding source code of your service.
* **Commercial License:** To deploy WarpGate in proprietary infrastructure or commercial inference endpoints without AGPL-3.0 copyleft obligations, see [`COMMERCIAL-LICENSE.md`](COMMERCIAL-LICENSE.md) or contact `support@warpgate.systems`.

## Citation

If you use WarpGate in research or production infrastructure, please cite:

```bibtex
@misc{thornburg2026warpgate,
  author       = {Thornburg, Slade Izak},
  title        = {WarpGate: Calibration-Free Vectorized CUDA Weight Compression for High-Throughput BF16 LLM Inference},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25028513},
  url          = {https://doi.org/10.5281/zenodo.25028513}
}
```
