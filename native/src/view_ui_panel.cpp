#include "umr/view_ui_panel.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <sstream>
namespace umr {
namespace {
using Rect = std::array<double, 4>;
using Color = std::array<double, 4>;
using RGB = std::array<double, 3>;
template <size_t N> Value array(const std::array<double, N> &v) {
  auto out = Value::array();
  for (auto x : v)
    out.items.push_back(Value::floating(x));
  return out;
}
double num(const Value &v) {
  return v.kind == Value::Kind::Float ? v.real : std::stod(v.text);
}
double get(const Value &v, const char *key, double fallback) {
  auto p = v.find(key);
  return p ? num(*p) : fallback;
}
bool flag(const Value &v, const char *key, bool fallback = false) {
  auto p = v.find(key);
  return p ? p->truth() : fallback;
}
} // namespace
ViewPanel make_view_ui_panel(Value &ui, int width, int height, int requested,
                             int64_t count, bool source_available, double now) {
  ViewPanel result{Value::object(), Value::array()};
  Color normal{.88, .89, .90, 1.}, grey{.90, .91, .92, 1.},
      title{.90, .92, .94, 1.}, active{.20, .48, .72, 1.};
  RGB dark{.12, .13, .14}, white{.98, .99, .98};
  auto pulse = [&](const std::string &key, double duration = .18) {
    auto p = ui.find("pulse");
    auto value = p ? p->find(key) : nullptr;
    return value && value->kind != Value::Kind::Null &&
           (now - num(*value)) <= duration;
  };
  auto bg = [&](const std::string &key, Color color, double duration = .18) {
    return pulse(key, duration) ? active : color;
  };
  auto fg = [&](const std::string &key, double duration = .18) {
    return pulse(key, duration) ? white : dark;
  };
  auto rect = [&](Rect r, Color c) {
    auto v = Value::object();
    v.set("kind", Value::string("rect"));
    v.set("rect", array(r));
    v.set("rgba", array(c));
    result.commands.items.push_back(v);
  };
  auto label = [&](Rect r, const std::string &text, Color c, RGB color) {
    auto v = Value::object();
    v.set("kind", Value::string("label"));
    v.set("rect", array(r));
    v.set("text", Value::string(text));
    v.set("rgba", array(c));
    v.set("rgb", array(color));
    result.commands.items.push_back(v);
  };
  auto control = [&](const std::string &name, Rect r) {
    auto v = Value::object();
    v.set("rect", array(r));
    result.controls.set(name, v);
  };
  int panel = std::max(240, std::min(requested, std::max(240, width / 2)));
  ui.set("panel_x", Value::floating(0.));
  ui.set("panel_w", Value::floating(panel));
  rect({0, 0, double(panel), double(height)}, {.98, .98, .96, 1.});
  rect({double(panel - 1), 0, 1, double(height)}, {.78, .80, .82, 1.});
  double x = 16, w = panel - 32, y = 14;
  int64_t cursor =
      std::max<int64_t>(0, std::min<int64_t>(get(ui, "frame_cursor", 0),
                                             std::max<int64_t>(0, count - 1)));
  ui.set("frame_cursor", Value::integer(std::to_string(cursor)));
  label({x, y, w, 32}, "Retarget Controls", title, {.10, .12, .14});
  y += 46;
  Rect play{x, y, (w - 8) * .55, 32},
      reset{x + play[2] + 8, y, w - play[2] - 8, 32};
  label(play, flag(ui, "paused", true) ? "Play (Space)" : "Pause (Space)",
        bg("play", normal), fg("play"));
  label(reset, "Reset (R)", bg("reset", normal), fg("reset"));
  control("play", play);
  control("reset", reset);
  y += 42;
  Rect back{x, y, (w - 8) * .5, 30},
      forward{x + back[2] + 8, y, w - back[2] - 8, 30};
  label(back, "(Q) -1s", bg("seek_back", grey), fg("seek_back"));
  label(forward, "(E) +1s", bg("seek_forward", grey), fg("seek_forward"));
  control("seek_back", back);
  control("seek_forward", forward);
  y += 48;
  label({x, y, w, 32}, "Frame timeline", title, {.10, .12, .14});
  y += 32;
  label({x, y, w, 32},
        "Frame " + std::to_string(cursor + 1) + " / " +
            std::to_string(std::max<int64_t>(1, count)),
        title, {.16, .17, .18});
  y += 36;
  auto slider = [&](const std::string &name, double ratio) {
    Rect r{x, y + 8, w, 8}, hit{x, y - 8, w, 32};
    double fill = w * ratio, handle = x + fill;
    rect(r, {.78, .81, .84, 1.});
    rect({x, y + 8, fill, 8}, {.20, .55, .78, 1.});
    rect({handle - 4, y + 3, 8, 18}, {.10, .12, .14, 1.});
    control(name, r);
    result.controls.find(name)->set("hit_rect", array(hit));
  };
  slider("frame_slider",
         count <= 1 ? 0. : double(cursor) / std::max<int64_t>(1, count - 1));
  y += 50;
  bool locked = flag(ui, "lock_camera", true);
  Rect camera{x, y, w, 32};
  label(camera, locked ? "Fixed camera (F): ON" : "Fixed camera (F): OFF",
        locked || pulse("camera_lock") ? active : normal,
        locked || pulse("camera_lock") ? white : dark);
  control("camera_lock", camera);
  y += 46;
  bool ghost = flag(ui, "ghost_enabled");
  Rect ghost_rect{x, y, w, 32};
  label(ghost_rect, ghost ? "Ghost trail (G): ON" : "Ghost trail (G): OFF",
        ghost || pulse("ghost_toggle") ? active : normal,
        ghost || pulse("ghost_toggle") ? white : dark);
  control("ghost_toggle", ghost_rect);
  y += 38;
  Rect clear{x, y, w, 32};
  label(clear, "Clear ghosts (C)", bg("ghost_clear", grey), fg("ghost_clear"));
  control("ghost_clear", clear);
  y += 38;
  double seconds = std::clamp(get(ui, "ghost_interval_seconds", 1), 0., 5.);
  size_t ghosts = ui.find("ghosts") ? ui.find("ghosts")->items.size() : 0;
  std::ostringstream status;
  status << "Ghost interval " << std::fixed << std::setprecision(1) << seconds
         << "s   Ghosts " << ghosts;
  label({x, y, w, 32}, status.str(), title, dark);
  y += 36;
  slider("ghost_interval_slider", seconds / 5.);
  y += 50;
  Rect snapshot{x, y, w, 32};
  label(snapshot, "Snapshot (Ctrl+P)", bg("snapshot", grey, .6),
        fg("snapshot", .6));
  control("snapshot", snapshot);
  y += 38;
  bool recording = flag(ui, "recording");
  Rect record{x, y, w, 32};
  label(record,
        recording ? "Stop recording (Ctrl+V)" : "Record screen (Ctrl+V)",
        recording ? active : bg("record", grey),
        recording ? white : fg("record"));
  control("record", record);
  y += 46;
  label({x, y, w, 32}, "Overlays", title, dark);
  y += 38;
  Rect row{x, y, w, 28}, box{x, y + 5, 18, 18}, text{x + 26, y, w - 26, 28};
  bool checked = flag(ui, "show_source_slots") && source_available;
  Color box_bg = checked ? Color{.18, .50, .36, 1.} : grey;
  if (!source_available)
    box_bg = {.94, .94, .94, 1.};
  label(box, checked ? "x" : "", box_bg,
        checked ? RGB{.98, .98, .94} : RGB{.16, .17, .18});
  label(text, "Source motion", title,
        source_available ? RGB{.16, .17, .18} : RGB{.58, .58, .56});
  control("source", row);
  result.controls.find("source")->set("key",
                                      Value::string("show_source_slots"));
  result.controls.find("source")->set("available",
                                      Value::logical(source_available));
  return result;
}
} // namespace umr
