#pragma once
#include "umr/value.hpp"
namespace umr {
struct ViewPanel {
  Value controls, commands;
};
ViewPanel make_view_ui_panel(Value &ui, int width, int height, int panel_width,
                             int64_t frame_count, bool source_available,
                             double now);
} // namespace umr
