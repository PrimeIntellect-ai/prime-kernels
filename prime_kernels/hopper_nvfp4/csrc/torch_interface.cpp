#include <torch/all.h>
#include <torch/library.h>
#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor> quantize_weight_nvfp4(const torch::Tensor& w, const torch::Tensor& global_scale);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_act_nvfp4(const torch::Tensor& x, double global_scale_inv);
std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp8(const torch::Tensor& x);
void dequantize_mxfp8(const torch::Tensor& x, torch::Tensor& out);
std::tuple<torch::Tensor, torch::Tensor> route_renormalize(const torch::Tensor& logits, int64_t top_k);
void moe_finalize(const torch::Tensor& y, const torch::Tensor& topk_weights, torch::Tensor& out);

TORCH_LIBRARY_FRAGMENT(hopper_nvfp4, m) {
  m.def("quantize_weight(Tensor w, Tensor global_scale) -> (Tensor, Tensor)");
  m.impl("quantize_weight", torch::kCUDA, &quantize_weight_nvfp4);
  m.def("quantize_act(Tensor x, float global_scale_inv) -> (Tensor, Tensor, Tensor)");
  m.impl("quantize_act", torch::kCUDA, &quantize_act_nvfp4);
  m.def("quantize_mxfp8(Tensor x) -> (Tensor, Tensor)");
  m.impl("quantize_mxfp8", torch::kCUDA, &quantize_mxfp8);
  m.def("dequantize_mxfp8(Tensor x, Tensor(a!) out) -> ()");
  m.impl("dequantize_mxfp8", torch::kCUDA, &dequantize_mxfp8);
  m.def("route(Tensor logits, int top_k) -> (Tensor, Tensor)");
  m.impl("route", torch::kCUDA, &route_renormalize);
  m.def("moe_finalize(Tensor y, Tensor topk_weights, Tensor(a!) out) -> ()");
  m.impl("moe_finalize", torch::kCUDA, &moe_finalize);
}

PYBIND11_MODULE(_C, m) {}
