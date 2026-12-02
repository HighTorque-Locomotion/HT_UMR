#pragma once
#include "umr/array.hpp"
#include "umr/training_surface.hpp"
#include <array>
namespace umr {
std::vector<bool>
training_exterior_mask(at::Tensor vertices, at::Tensor faces,
                       const std::vector<std::array<double, 3>> &points,
                       const std::vector<std::array<double, 3>> &normals,
                       const std::vector<int> &ids,
                       const SurfaceSamplingOptions &, Cache *trace = nullptr);
at::Tensor training_embree_hits(at::Tensor, at::Tensor, at::Tensor, at::Tensor);
} // namespace umr
