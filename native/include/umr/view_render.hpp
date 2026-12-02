#pragma once
#include "umr/view_data.hpp"
#include <functional>
#include <mujoco/mujoco.h>
#include <span>
namespace umr {
using ViewFrameSink = std::function<void(size_t, std::span<const std::byte>)>;
void render_view_frames(const std::filesystem::path &xml, const Array &qpos,
                        const Value &options, const Cache &overlays,
                        const ViewFrameSink &sink);
void configure_view_model(mjModel *, const Value &options);
void draw_view_overlays(mjvScene &, const mjModel *, const mjData *,
                        const Cache &, int64_t frame);
} // namespace umr
