#pragma once
#include "umr/array.hpp"
#include <filesystem>
namespace umr {
struct ObjectMotionOptions {
  std::string output_up = "z";
  bool convert_y_up = true, ground_align = false;
  double floor_y = 0, ground_offset = 0, scale = 1;
};
Cache read_object_motion(const std::filesystem::path &,
                         const std::vector<int32_t> &,
                         const ObjectMotionOptions &);
} // namespace umr
