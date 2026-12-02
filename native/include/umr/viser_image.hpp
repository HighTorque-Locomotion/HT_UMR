#pragma once
#include "umr/value.hpp"
#include <cstdint>
#include <vector>
namespace umr {
struct ViserImage {
  int width = 0, height = 0, channels = 0;
  std::vector<uint8_t> pixels;
};
ViserImage viser_rgb_frame(const ViserImage &, int width, int height);
ViserImage viser_resize_lanczos(const ViserImage &, int width, int height);
} // namespace umr
