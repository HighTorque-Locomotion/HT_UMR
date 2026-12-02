#pragma once
#include <ATen/ATen.h>
namespace umr {
// SOMA identity backend's default order-1, hard-constraint, no-jitter solve.
class SomaLaplacian {
  at::Tensor unknown_, constrained_, btilde_, fg_, ff_, factor_;

public:
  SomaLaplacian(at::Tensor vertices, at::Tensor faces, at::Tensor anchors);
  at::Tensor forward(at::Tensor deformed) const;
  at::Tensor btilde() const { return btilde_; }
  at::Tensor factor() const { return factor_; }
  at::Tensor ff() const { return ff_; }
  at::Tensor fg() const { return fg_; }
};
} // namespace umr
