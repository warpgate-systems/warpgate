// warpgate_torch.cpp -- PyBind11 / PyTorch binding for the WarpGate v7.1 C ABI.
// Every call runs on the current PyTorch CUDA stream of the tensor's device; buffers come from
// the PyTorch caching allocator, so results are stream-safe with surrounding PyTorch work.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <string>
#include <vector>

#include "warpgate_cuda.h"

namespace {

std::string status_message(warpgate_status_t st) {
    std::string msg = warpgate_status_string(st);
    if (st == WARPGATE_ERR_CUDA) {
        msg += " (";
        msg += cudaGetErrorString(static_cast<cudaError_t>(warpgate_last_cuda_error()));
        msg += ")";
    }
    return msg;
}

#define WG_TORCH_CHECK(expr)                                                              \
    do {                                                                                  \
        warpgate_status_t wg_st_ = (expr);                                                \
        TORCH_CHECK(wg_st_ == WARPGATE_OK, "WarpGate: ", #expr, " failed: ", status_message(wg_st_)); \
    } while (0)

void check_bf16_cuda(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be torch.bfloat16, got ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_blob(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kByte, name, " must be torch.uint8");
    TORCH_CHECK(t.dim() == 1 && t.is_contiguous(), name, " must be a contiguous 1-D tensor");
}

bool is_aligned16(const at::Tensor& t) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0;
}

// Compressed blobs must be 16-byte aligned; realign (copy) views that are not.
at::Tensor aligned_blob(const at::Tensor& blob) {
    return is_aligned16(blob) ? blob : blob.clone();
}

int64_t checked_numel(const at::Tensor& t) {
    const int64_t n = t.numel();
    TORCH_CHECK(static_cast<uint64_t>(n) <= WARPGATE_MAX_ELEMENTS,
                "WarpGate supports at most 2^32-1 elements per tensor, got ", n);
    return n;
}

at::Tensor new_workspace(const at::Tensor& like) {
    return at::empty({static_cast<int64_t>(warpgate_workspace_bytes())}, like.options().dtype(at::kByte));
}

// ---------------------------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor> build_exp_lut(const at::Tensor& x) {
    check_bf16_cuda(x, "x");
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n = checked_numel(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    at::Tensor ws = new_workspace(x);
    at::Tensor lut256 = at::empty({256}, x.options().dtype(at::kByte));
    at::Tensor top15 = at::empty({16}, x.options().dtype(at::kByte));
    WG_TORCH_CHECK(warpgate_build_exp_lut(x.data_ptr(), static_cast<size_t>(n), ws.data_ptr(),
                                          lut256.data_ptr<uint8_t>(), top15.data_ptr<uint8_t>(), stream.stream()));
    return {lut256, top15};
}

at::Tensor make_workspace(const at::Tensor& like) {
    TORCH_CHECK(like.is_cuda(), "workspace reference tensor must be on CUDA");
    return new_workspace(like);
}

int64_t analyze(const at::Tensor& x, const at::Tensor& ws) {
    check_bf16_cuda(x, "x");
    TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == at::kByte &&
                    ws.numel() >= static_cast<int64_t>(warpgate_workspace_bytes()),
                "workspace must be a CUDA uint8 tensor of at least ", warpgate_workspace_bytes(), " bytes");
    TORCH_CHECK(ws.device() == x.device(), "workspace and x must be on the same device");
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n = checked_numel(x);
    uint32_t count = 0;
    WG_TORCH_CHECK(warpgate_analyze_bf16_gpu(x.data_ptr(), static_cast<size_t>(n), ws.data_ptr(), &count,
                                             at::cuda::getCurrentCUDAStream().stream()));
    return static_cast<int64_t>(count);
}

void encode_into(const at::Tensor& x, const at::Tensor& ws, int64_t outlier_count, const at::Tensor& out) {
    check_bf16_cuda(x, "x");
    check_blob(out, "out");
    TORCH_CHECK(is_aligned16(out), "out must be 16-byte aligned");
    TORCH_CHECK(outlier_count >= 0 && outlier_count <= 0xFFFFFFFFll, "invalid outlier_count");
    TORCH_CHECK(ws.device() == x.device() && out.device() == x.device(), "x, workspace and out must share a device");
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t n = checked_numel(x);
    WG_TORCH_CHECK(warpgate_encode_bf16_gpu(x.data_ptr(), static_cast<size_t>(n), ws.data_ptr(),
                                            static_cast<uint32_t>(outlier_count), out.data_ptr(),
                                            static_cast<size_t>(out.numel()),
                                            at::cuda::getCurrentCUDAStream().stream()));
}

// Exact-size compression: analyze (one sync for the outlier count) -> allocate -> async encode.
at::Tensor compress(const at::Tensor& x_in) {
    TORCH_CHECK(x_in.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x_in.scalar_type() == at::kBFloat16, "x must be torch.bfloat16, got ", x_in.scalar_type());
    const c10::cuda::CUDAGuard guard(x_in.device());
    const at::Tensor x = x_in.contiguous().reshape({-1});
    at::Tensor ws = new_workspace(x);
    const int64_t count = analyze(x, ws);
    const size_t total = warpgate_compressed_size(static_cast<size_t>(x.numel()), static_cast<uint32_t>(count));
    TORCH_CHECK(total > 0, "WarpGate: invalid compressed size");
    at::Tensor out = at::empty({static_cast<int64_t>(total)}, x.options().dtype(at::kByte));
    encode_into(x, ws, count, out);
    return out;
}

void decompress_into(const at::Tensor& blob_in, const at::Tensor& out) {
    check_blob(blob_in, "blob");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous(),
                "out must be a contiguous CUDA bfloat16 tensor");
    TORCH_CHECK(out.device() == blob_in.device(), "blob and out must be on the same device");
    const c10::cuda::CUDAGuard guard(out.device());
    const at::Tensor blob = aligned_blob(blob_in);
    const int64_t n = checked_numel(out);
    WG_TORCH_CHECK(warpgate_decompress_bf16_gpu(blob.data_ptr(), static_cast<size_t>(blob.numel()),
                                                n ? out.data_ptr() : nullptr, static_cast<size_t>(n),
                                                at::cuda::getCurrentCUDAStream().stream()));
}

at::Tensor decompress(const at::Tensor& blob, std::vector<int64_t> shape) {
    check_blob(blob, "blob");
    at::Tensor out = at::empty(shape, blob.options().dtype(at::kBFloat16));
    decompress_into(blob, out);
    return out;
}

at::Tensor fused_dot(const at::Tensor& blob_in, const at::Tensor& x_in) {
    check_blob(blob_in, "blob");
    TORCH_CHECK(x_in.is_cuda() && x_in.scalar_type() == at::kFloat, "x must be a CUDA float32 tensor");
    TORCH_CHECK(x_in.device() == blob_in.device(), "blob and x must be on the same device");
    const c10::cuda::CUDAGuard guard(x_in.device());
    const at::Tensor blob = aligned_blob(blob_in);
    const at::Tensor x = x_in.contiguous().reshape({-1});
    const int64_t n = checked_numel(x);
    at::Tensor result = at::empty({}, x.options());
    WG_TORCH_CHECK(warpgate_fused_dot_bf16_gpu(blob.data_ptr(), static_cast<size_t>(blob.numel()),
                                               static_cast<size_t>(n), x.data_ptr<float>(),
                                               result.data_ptr<float>(),
                                               at::cuda::getCurrentCUDAStream().stream()));
    return result;
}

py::dict layout(int64_t n, int64_t outlier_count) {
    TORCH_CHECK(n >= 0 && outlier_count >= 0 && outlier_count <= 0xFFFFFFFFll, "invalid arguments");
    warpgate_layout_t L;
    WG_TORCH_CHECK(warpgate_layout(static_cast<uint64_t>(n), static_cast<uint32_t>(outlier_count), &L));
    py::dict d;
    d["num_elements"] = L.num_elements;
    d["num_vec8"] = L.num_vec8;
    d["outlier_count"] = L.outlier_count;
    d["nibble_offset"] = L.nibble_offset;
    d["nibble_bytes"] = L.nibble_bytes;
    d["mantissa_offset"] = L.mantissa_offset;
    d["mantissa_bytes"] = L.mantissa_bytes;
    d["outlier_index_offset"] = L.outlier_index_offset;
    d["outlier_exp_offset"] = L.outlier_exp_offset;
    d["total_bytes"] = L.total_bytes;
    return d;
}

int64_t compressed_bound(int64_t n) {
    TORCH_CHECK(n >= 0 && static_cast<uint64_t>(n) <= WARPGATE_MAX_ELEMENTS, "invalid element count");
    return static_cast<int64_t>(warpgate_compressed_bound(static_cast<size_t>(n)));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "WarpGate v7.1 bit-exact BF16 GPU codec";
    m.def("compress", &compress, "Bit-exact compress a CUDA bfloat16 tensor (any shape) to a uint8 blob",
          py::arg("x"));
    m.def("decompress", &decompress, "Decompress a blob into a new bfloat16 tensor of the given shape",
          py::arg("blob"), py::arg("shape"));
    m.def("decompress_into", &decompress_into, "Decompress a blob into a preallocated contiguous bfloat16 tensor",
          py::arg("blob"), py::arg("out"));
    m.def("make_workspace", &make_workspace, "Allocate a device workspace on the device of `like`", py::arg("like"));
    m.def("analyze", &analyze, "Build the exponent LUT into `workspace` and return the outlier count (1 sync)",
          py::arg("x"), py::arg("workspace"));
    m.def("encode_into", &encode_into, "Async encode into a preallocated blob after analyze()",
          py::arg("x"), py::arg("workspace"), py::arg("outlier_count"), py::arg("out"));
    m.def("build_exp_lut", &build_exp_lut, "Return (lut256[256], top15_lut[16]) computed on-device", py::arg("x"));
    m.def("fused_dot", &fused_dot, "Dot product of a compressed bfloat16 vector with a float32 vector",
          py::arg("blob"), py::arg("x"));
    m.def("layout", &layout, "Blob section offsets for n elements and an outlier count",
          py::arg("n"), py::arg("outlier_count"));
    m.def("compressed_bound", &compressed_bound, "Worst-case blob size for n elements", py::arg("n"));
    m.def("workspace_bytes", []() { return static_cast<int64_t>(warpgate_workspace_bytes()); });
    m.def("version", []() { return std::string(warpgate_version_string()); });
}
