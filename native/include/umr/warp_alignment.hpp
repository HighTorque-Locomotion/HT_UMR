#pragma once
#include <ATen/ATen.h>
#include <filesystem>
#include <memory>
namespace umr {
// Native Warp 1.19.0 loader/compiler. The bundle contains native/ and bin/
// only; no Python runtime is loaded. Generated sources are pinned in
// reference/.
class WarpAlignment {
public:
  WarpAlignment(const std::filesystem::path &bundle,
                const std::filesystem::path &sources,
                const std::filesystem::path &cache, at::Device device);
  ~WarpAlignment();
  at::Tensor align(at::Tensor target, at::Tensor source, at::Tensor offsets,
                   at::Tensor counts);
  at::Tensor rodrigues(at::Tensor target, at::Tensor source);
  std::pair<at::Tensor, at::Tensor> raw_align(at::Tensor target,
                                              at::Tensor source,
                                              at::Tensor offsets,
                                              at::Tensor counts);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace umr
