#pragma once
#include "umr/mhr.hpp"
#include "umr/soma_laplacian.hpp"
#include "umr/soma_tetra.hpp"
namespace umr {
class MhrIdentity {
  std::unique_ptr<MhrModel> model_;
  std::unique_ptr<SomaTetraTransfer> transfer_;
  std::unique_ptr<SomaLaplacian> blend_;

public:
  MhrIdentity(const std::filesystem::path &, bool low, at::Device,
              at::Tensor low_faces = {});
  at::Tensor forward(at::Tensor identity, at::Tensor scale,
                     at::Tensor flex = {});
};
} // namespace umr
