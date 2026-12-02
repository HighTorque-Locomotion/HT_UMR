#pragma once
#include <torch/nn.h>
namespace umr {
struct CorrespondenceModelImpl : torch::nn::Module {
  at::Tensor template_points;
  torch::nn::Sequential encoder, decoder;
  int64_t num_points;
  CorrespondenceModelImpl(at::Tensor template_points, int64_t latent = 1024,
                          int64_t hidden = 512, bool zero_residual = true);
  std::tuple<at::Tensor, at::Tensor, at::Tensor> forward(at::Tensor points);
};
TORCH_MODULE(CorrespondenceModel);
struct CorrespondenceLoss {
  at::Tensor chamfer, repulsion, regular, edge, total;
};
CorrespondenceLoss
correspondence_loss(at::Tensor recon, at::Tensor residual, at::Tensor target,
                    at::Tensor edges, int64_t repulsion_k = 8,
                    double radius = .04, double chamfer_weight = 1.,
                    double repulsion_weight = .01,
                    double residual_weight = .001, double edge_weight = .01);
struct AdamState {
  at::Tensor step, average, squared_average;
};
class CorrespondenceAdamW {
  std::vector<at::Tensor> parameters_;
  std::vector<AdamState> state_;

public:
  explicit CorrespondenceAdamW(std::vector<at::Tensor> parameters);
  void step(double learning_rate);
  const std::vector<AdamState> &state() const { return state_; }
};
} // namespace umr
