#pragma once
#include <ATen/ATen.h>
#include <filesystem>
#include <memory>
namespace umr {
// Loads the vendor-supplied TorchScript asset directly; no Python export step.
class MhrModel {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  MhrModel(const std::filesystem::path &, at::Device);
  ~MhrModel();
  std::vector<at::Tensor> forward(at::Tensor identity, at::Tensor scale,
                                  at::Tensor flex = {});
};
} // namespace umr
