#include <torch/all.h>
#include <torch/extension.h>
#include <torch/library.h>

namespace hopper_mxfp4 {
std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp4(const torch::Tensor& x);
std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_e8m0(const torch::Tensor& x, int64_t block);
}  // namespace hopper_mxfp4

TORCH_LIBRARY(hopper_mxfp4, m) {
  m.def("quantize_mxfp4(Tensor x) -> (Tensor, Tensor)");
  m.def("quantize_fp8_e8m0(Tensor x, int block) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(hopper_mxfp4, CUDA, m) {
  m.impl("quantize_mxfp4", &hopper_mxfp4::quantize_mxfp4);
  m.impl("quantize_fp8_e8m0", &hopper_mxfp4::quantize_fp8_e8m0);
}

PYBIND11_MODULE(_C, m) {}
