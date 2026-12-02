#pragma once
#include <ATen/ATen.h>
namespace umr {
struct PointNormalization {
  at::Tensor points, centers, scales;
};
PointNormalization
normalize_training_points(at::Tensor, const std::string &,
                          const std::vector<at::Tensor> &meshes = {});
at::Tensor sort_training_template(at::Tensor, const std::string &);
at::Tensor training_knn_edges(at::Tensor, int64_t);
at::Tensor training_geodesic_edges(at::Tensor, at::Tensor, at::Tensor,
                                   at::Tensor, int64_t);
} // namespace umr
