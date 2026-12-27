#include <torch/all.h>
#include <torch/library.h>
#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor> quantize_weight_nvfp4(const torch::Tensor& w, const torch::Tensor& global_scale);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_act_nvfp4(const torch::Tensor& x, double global_scale_inv);
std::tuple<torch::Tensor, torch::Tensor> quantize_act_f16_nvfp4(const torch::Tensor& x, double global_scale_inv);
std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp8(const torch::Tensor& x);
void dequantize_mxfp8(const torch::Tensor& x, torch::Tensor& out);
std::tuple<torch::Tensor, torch::Tensor> route_renormalize(const torch::Tensor& logits, int64_t top_k);
void moe_finalize(const torch::Tensor& y, const torch::Tensor& topk_weights, torch::Tensor& out);
std::tuple<torch::Tensor, torch::Tensor> repack_weight_nvfp4(const torch::Tensor& packed, const torch::Tensor& sf);
std::tuple<torch::Tensor, torch::Tensor> repack_mxfp8_weight(const torch::Tensor& q, const torch::Tensor& s);
void mxfp8_linear(const torch::Tensor& x, const torch::Tensor& codes, const torch::Tensor& scales, torch::Tensor& out,
                  int64_t block_m);
torch::Tensor dequant_act_nvfp4(const torch::Tensor& packed, const torch::Tensor& sf);
void moe_gemm_f16a_nvfp4(const torch::Tensor& act, const torch::Tensor& a_scale, const torch::Tensor& w_codes,
                         const torch::Tensor& w_scales, const torch::Tensor& w_scale2, torch::Tensor& out,
                         const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                         const torch::Tensor& num_post_padded, int64_t top_k, bool a_per_token, bool gated,
                         int64_t block_m);
void moe_gemm_nvfp4(const torch::Tensor& a_packed, const torch::Tensor& a_sf, const torch::Tensor& a_scale,
                    const torch::Tensor& w_codes, const torch::Tensor& w_scales, const torch::Tensor& w_scale2,
                    torch::Tensor& out, const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded, int64_t top_k, bool a_per_token, bool gated,
                    int64_t block_m);

TORCH_LIBRARY_FRAGMENT(hopper_nvfp4, m) {
  m.def("quantize_weight(Tensor w, Tensor global_scale) -> (Tensor, Tensor)");
  m.impl("quantize_weight", torch::kCUDA, &quantize_weight_nvfp4);
  m.def("quantize_act(Tensor x, float global_scale_inv) -> (Tensor, Tensor, Tensor)");
  m.impl("quantize_act", torch::kCUDA, &quantize_act_nvfp4);
  m.def("quantize_act_f16(Tensor x, float global_scale_inv) -> (Tensor, Tensor)");
  m.impl("quantize_act_f16", torch::kCUDA, &quantize_act_f16_nvfp4);
  m.def("quantize_mxfp8(Tensor x) -> (Tensor, Tensor)");
  m.impl("quantize_mxfp8", torch::kCUDA, &quantize_mxfp8);
  m.def("dequantize_mxfp8(Tensor x, Tensor(a!) out) -> ()");
  m.impl("dequantize_mxfp8", torch::kCUDA, &dequantize_mxfp8);
  m.def("route(Tensor logits, int top_k) -> (Tensor, Tensor)");
  m.impl("route", torch::kCUDA, &route_renormalize);
  m.def("moe_finalize(Tensor y, Tensor topk_weights, Tensor(a!) out) -> ()");
  m.impl("moe_finalize", torch::kCUDA, &moe_finalize);
  m.def("repack_weight(Tensor packed, Tensor sf) -> (Tensor, Tensor)");
  m.impl("repack_weight", torch::kCUDA, &repack_weight_nvfp4);
  m.def(
      "moe_gemm(Tensor a_packed, Tensor a_sf, Tensor a_scale, Tensor w_codes, Tensor w_scales, Tensor w_scale2, "
      "Tensor(a!) out, Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, int top_k, bool a_per_token, "
      "bool gated, int block_m) -> ()");
  m.impl("moe_gemm", torch::kCUDA, &moe_gemm_nvfp4);
  m.def("repack_mxfp8_weight(Tensor q, Tensor s) -> (Tensor, Tensor)");
  m.impl("repack_mxfp8_weight", torch::kCUDA, &repack_mxfp8_weight);
  m.def("mxfp8_linear(Tensor x, Tensor codes, Tensor scales, Tensor(a!) out, int block_m) -> ()");
  m.impl("mxfp8_linear", torch::kCUDA, &mxfp8_linear);
  m.def("dequant_act(Tensor packed, Tensor sf) -> Tensor");
  m.impl("dequant_act", torch::kCUDA, &dequant_act_nvfp4);
  m.def(
      "moe_gemm_f16a(Tensor act, Tensor a_scale, Tensor w_codes, Tensor w_scales, Tensor w_scale2, Tensor(a!) out, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, int top_k, bool a_per_token, bool gated, "
      "int block_m) -> ()");
  m.impl("moe_gemm_f16a", torch::kCUDA, &moe_gemm_f16a_nvfp4);
}

PYBIND11_MODULE(_C, m) {}
