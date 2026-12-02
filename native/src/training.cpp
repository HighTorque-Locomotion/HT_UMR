#include "umr/training.hpp"
#include <cmath>
namespace umr {
CorrespondenceModelImpl::CorrespondenceModelImpl(at::Tensor points,
                                                 int64_t latent, int64_t hidden,
                                                 bool zero_residual)
    : num_points(points.size(0)) {
  template_points = register_buffer("template_points", points.to(at::kFloat));
  encoder = register_module("encoder", torch::nn::Sequential());
  // Push individually: C++ function-argument evaluation order must not reorder
  // random parameter initialization relative to the Python constructor.
  encoder->push_back(torch::nn::Conv1d(torch::nn::Conv1dOptions(3, 64, 1)));
  encoder->push_back(torch::nn::BatchNorm1d(64));
  encoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)));
  encoder->push_back(torch::nn::Conv1d(torch::nn::Conv1dOptions(64, 128, 1)));
  encoder->push_back(torch::nn::BatchNorm1d(128));
  encoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)));
  encoder->push_back(torch::nn::Conv1d(torch::nn::Conv1dOptions(128, 512, 1)));
  encoder->push_back(torch::nn::BatchNorm1d(512));
  encoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)));
  encoder->push_back(
      torch::nn::Conv1d(torch::nn::Conv1dOptions(512, latent, 1)));
  decoder = register_module("decoder", torch::nn::Sequential());
  decoder->push_back(torch::nn::Linear(latent, hidden));
  decoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)));
  decoder->push_back(torch::nn::Linear(hidden, hidden));
  decoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)));
  decoder->push_back(torch::nn::Linear(hidden, num_points * 3));
  if (zero_residual) {
    torch::nn::init::zeros_(decoder->at<torch::nn::LinearImpl>(4).weight);
    torch::nn::init::zeros_(decoder->at<torch::nn::LinearImpl>(4).bias);
  }
}
std::tuple<at::Tensor, at::Tensor, at::Tensor>
CorrespondenceModelImpl::forward(at::Tensor points) {
  auto latent = std::get<0>(encoder->forward(points.transpose(1, 2)).max(-1));
  auto residual =
      decoder->forward(latent).reshape({points.size(0), num_points, 3});
  return {template_points.unsqueeze(0) + residual, residual, latent};
}
CorrespondenceLoss correspondence_loss(at::Tensor recon, at::Tensor residual,
                                       at::Tensor target, at::Tensor edges,
                                       int64_t k, double radius, double cw,
                                       double pw, double rw, double ew) {
  CorrespondenceLoss out;
  auto dist = at::cdist(recon, target, 2.).pow(2);
  out.chamfer =
      std::get<0>(dist.min(2)).mean() + std::get<0>(dist.min(1)).mean();
  if (recon.size(1) <= 1 || k <= 0 || radius <= 0.)
    out.repulsion = at::zeros({}, recon.options());
  else {
    k = std::min(k, recon.size(1) - 1);
    auto dist2 = at::cdist(recon, recon, 2.).pow(2);
    auto eye =
        at::eye(recon.size(1), recon.options().dtype(at::kBool)).unsqueeze(0);
    dist2 = dist2.masked_fill(eye, INFINITY);
    auto nearest = std::get<0>(dist2.topk(k, -1, false));
    out.repulsion = at::exp(-nearest / (radius * radius)).mean();
  }
  out.regular = residual.pow(2).mean();
  if (!edges.defined() || edges.numel() == 0)
    out.edge = at::zeros({}, residual.options());
  else {
    using namespace at::indexing;
    auto delta = residual.index({Slice(), edges.select(1, 0), Slice()}) -
                 residual.index({Slice(), edges.select(1, 1), Slice()});
    out.edge = delta.pow(2).sum(-1).mean();
  }
  out.total =
      cw * out.chamfer + pw * out.repulsion + rw * out.regular + ew * out.edge;
  return out;
}
// AdamW operation order follows the pinned PyTorch 2.15.0 optim/adam.py,
// including CUDA foreach dispatch. License: reference/PyTorch-LICENSE.txt.
CorrespondenceAdamW::CorrespondenceAdamW(std::vector<at::Tensor> parameters)
    : parameters_(std::move(parameters)), state_(parameters_.size()) {}
void CorrespondenceAdamW::step(double lr) {
  at::NoGradGuard guard;
  std::vector<at::Tensor> params, grads, averages, squares, steps;
  for (size_t i = 0; i < parameters_.size(); ++i) {
    auto param = parameters_[i];
    auto grad = param.grad();
    if (!grad.defined())
      continue;
    auto &state = state_[i];
    if (!state.step.defined()) {
      state.step =
          at::zeros({}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
      state.average = at::zeros_like(param, at::MemoryFormat::Preserve);
      state.squared_average = at::zeros_like(param, at::MemoryFormat::Preserve);
    }
    params.push_back(param);
    grads.push_back(grad);
    averages.push_back(state.average);
    squares.push_back(state.squared_average);
    steps.push_back(state.step);
  }
  if (params.empty())
    return;
  for (auto &param : params)
    if (param.device() != params[0].device() ||
        param.scalar_type() != params[0].scalar_type())
      throw std::invalid_argument("Correspondence optimizer requires the "
                                  "model's uniform device and dtype");
  constexpr double beta1 = .9, beta2 = .999, eps = 1e-8, decay = 1e-4;
  if (params[0].is_cuda()) {
    at::_foreach_add_(
        steps,
        at::scalar_tensor(
            1., at::TensorOptions().dtype(at::kFloat).device(at::kCPU)),
        1.);
    at::_foreach_mul_(params, 1. - lr * decay);
    at::_foreach_lerp_(averages, grads, 1. - beta1);
    at::_foreach_mul_(squares, beta2);
    at::_foreach_addcmul_(squares, grads, grads, 1. - beta2);
    std::vector<at::Scalar> corrections, sizes;
    for (auto &step : steps) {
      double t = step.item<double>();
      sizes.emplace_back((lr / (1. - std::pow(beta1, t))) * -1.);
      corrections.emplace_back(std::pow(1. - std::pow(beta2, t), .5));
    }
    auto denom = at::_foreach_sqrt(squares);
    at::_foreach_div_(denom, corrections);
    at::_foreach_add_(denom, eps);
    at::_foreach_addcdiv_(params, averages, denom, sizes);
  } else {
    for (size_t i = 0; i < params.size(); ++i) {
      steps[i].add_(1);
      params[i].mul_(1. - lr * decay);
      averages[i].lerp_(grads[i], 1. - beta1);
      squares[i].mul_(beta2).addcmul_(grads[i], grads[i], 1. - beta2);
      double t = steps[i].item<double>();
      double size = lr / (1. - std::pow(beta1, t));
      double correction = std::pow(1. - std::pow(beta2, t), .5);
      auto denom = (squares[i].sqrt() / correction).add_(eps);
      params[i].addcdiv_(averages[i], denom, -size);
    }
  }
}
} // namespace umr
