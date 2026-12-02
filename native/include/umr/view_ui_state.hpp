#pragma once
#include "umr/value.hpp"
namespace umr {
void view_ui_control(Value &ui, const std::string &name, const Value &control,
                     double x, int64_t frame_count, double fps, double now);
void view_ui_key(Value &ui, int key, int action, int mods, int64_t frame_count,
                 double fps, double now);
void view_ui_slider(Value &ui, bool ghost, const Value &rect, double x,
                    int64_t frame_count);
void view_ui_ghost_sample(Value &ui, int64_t frame, double fps,
                          const Value &qpos);
int64_t view_ui_begin_tick(Value &ui, Value &timing, const Value &options,
                           int64_t frame_count, double fps, double now,
                           bool hold_back, bool hold_forward);
void view_ui_end_tick(Value &ui, const Value &options, int64_t frame_count);
} // namespace umr
