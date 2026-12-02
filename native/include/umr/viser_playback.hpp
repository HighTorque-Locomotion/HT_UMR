#pragma once
#include "umr/value.hpp"
#include <optional>
namespace umr {
struct ViserPlaybackTick {
  std::optional<int64_t> frame;
  double wait = 0, period = 0;
  bool finish_deadline = false, stopped_playing = false;
};
Value initial_viser_timing(double now);
ViserPlaybackTick begin_viser_tick(Value &state, Value &timing,
                                   int64_t frame_count, double fps,
                                   bool rate_limit, double now);
void end_viser_tick(Value &timing, const ViserPlaybackTick &,
                    double after_draw);
} // namespace umr
