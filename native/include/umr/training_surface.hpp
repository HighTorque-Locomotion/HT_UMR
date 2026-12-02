#pragma once
#include <ATen/ATen.h>
namespace umr {
struct SurfaceSamplingOptions {
  int64_t points = 4096, oversample = 8;
  uint64_t seed = 0;
  double curvature_weight = 0., curvature_power = 1.;
  bool exterior = false;
  std::string exterior_method = "normal_occlusion";
  double occlusion_distance = .12, ray_offset = 1e-4, ray_distance = 0.;
};
std::pair<at::Tensor, at::Tensor>
sample_training_surface(at::Tensor vertices, at::Tensor faces,
                        const SurfaceSamplingOptions &);
} // namespace umr
