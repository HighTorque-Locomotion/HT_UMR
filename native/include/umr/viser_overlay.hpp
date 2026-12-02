#pragma once
#include "umr/array.hpp"
#include "umr/value.hpp"
#include <mujoco/mujoco.h>
namespace umr {
Cache prepare_viser_overlay_frame(const mjModel *, const mjData *,
                                  const Cache &, int64_t frame);
Array viser_rgb_u8(const Array &);
} // namespace umr
