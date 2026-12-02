#pragma once
#include "umr/array.hpp"
#include "umr/value.hpp"
#include <ATen/ATen.h>
#include <array>
namespace umr {
// Data preparation shared by native visualization backends. No renderer yet.
Cache prepare_view_overlays(const Cache &result, const Value &options,
                            const Array &playback_frame_ids);
Cache prepare_view_camera(const Array &qpos, const Value &options);
} // namespace umr
namespace umr {
struct ViewCameraState {
  std::array<double, 3> lookat{}, smoothed{};
  double distance = 0., azimuth = 0., elevation = 0.;
  bool has_smoothed = false;
};
void update_view_camera(ViewCameraState &, const Value &options,
                        const std::array<double, 3> &robot_center,
                        const std::array<double, 3> &fixed_lookat,
                        double fixed_distance, int64_t frame_cursor,
                        bool smooth_state = true, bool update_lookat = true);
at::Tensor view_ground_colors(const at::Tensor &distances, double threshold,
                              double alpha);
} // namespace umr
