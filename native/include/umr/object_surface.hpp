#pragma once
#include <ATen/ATen.h>
#include <filesystem>
namespace umr {
at::Tensor object_surface_points(at::Tensor vertices, at::Tensor faces,
                                 int count, uint64_t seed);
at::Tensor object_points_from_obj(const std::filesystem::path &,
                                  const std::string &output_up,
                                  bool convert_y_up, int count, uint64_t seed,
                                  double object_scale, double mesh_scale);
at::Tensor object_points_from_mjcf(const std::filesystem::path &, int count,
                                   uint64_t seed, double mesh_scale);
} // namespace umr
