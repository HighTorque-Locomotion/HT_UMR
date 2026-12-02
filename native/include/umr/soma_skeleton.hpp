#pragma once
#include "umr/soma_regressor.hpp"
#include "umr/warp_alignment.hpp"
#include <map>
namespace umr {
// Default SOMA SkeletonTransfer: auto rotations, skip_endjoints=True,
// inverse LBS enabled, no frozen joints. No algorithm substitutions.
class SomaSkeletonTransfer {
public:
  SomaSkeletonTransfer(at::Tensor parents, at::Tensor bind, at::Tensor vertices,
                       at::Tensor weights, at::Tensor exclude,
                       WarpAlignment &warp);
  at::Tensor positions(at::Tensor target) const;
  at::Tensor rotations(at::Tensor positions, at::Tensor target);
  at::Tensor fit(at::Tensor target);
  const std::map<std::string, at::Tensor> &buffers() const { return buffers_; }

private:
  at::Tensor bind_;
  SomaJointRegressor regressor_;
  WarpAlignment &warp_;
  std::map<std::string, at::Tensor> buffers_;
};
} // namespace umr
