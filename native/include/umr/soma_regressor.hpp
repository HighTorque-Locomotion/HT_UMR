#pragma once
#include <ATen/ATen.h>
namespace umr {
class SomaJointRegressor {
  at::Tensor mask_, matrix_;

public:
  SomaJointRegressor(at::Tensor parents, at::Tensor bind, at::Tensor vertices,
                     at::Tensor weights, at::Tensor exclude);
  at::Tensor forward(at::Tensor vertices) const;
  at::Tensor mask() const { return mask_; }
  at::Tensor matrix() const { return matrix_; }
};
} // namespace umr
