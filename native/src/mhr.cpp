#include "umr/mhr.hpp"
#include <torch/script.h>
namespace umr {
struct MhrModel::Impl {
  torch::jit::Module module;
  at::Device device;
  Impl(const std::filesystem::path &path, at::Device d)
      : module(torch::jit::load(path.string(), d)), device(d) {}
};
MhrModel::MhrModel(const std::filesystem::path &p, at::Device d)
    : impl_(std::make_unique<Impl>(p, d)) {}
MhrModel::~MhrModel() = default;
std::vector<at::Tensor> MhrModel::forward(at::Tensor identity, at::Tensor scale,
                                          at::Tensor flex) {
  at::NoGradGuard guard;
  identity = identity.to(impl_->device);
  scale = scale.to(impl_->device);
  auto n = identity.size(0);
  auto pose = at::zeros({n, 136}, at::kFloat).to(impl_->device);
  if (flex.defined())
    pose.slice(1, 130, 136).copy_(flex.to(impl_->device));
  auto face = at::zeros({n, 72}, at::kFloat).to(impl_->device);
  auto result =
      impl_->module.forward({identity, at::cat({pose, scale}, 1), face});
  std::vector<at::Tensor> out;
  for (auto &v : result.toTuple()->elements())
    out.push_back(v.toTensor());
  return out;
}
} // namespace umr
