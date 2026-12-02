#include "umr/view_ui_state.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
namespace umr {
namespace {
double number(const Value &v) {
  return v.kind == Value::Kind::Float  ? v.real
         : v.kind == Value::Kind::Bool ? double(v.boolean)
                                       : std::stod(v.text);
}
double getnum(const Value &v, const char *key, double fallback) {
  auto p = v.find(key);
  return p ? number(*p) : fallback;
}
bool flag(const Value &v, const char *key, bool fallback = false) {
  auto p = v.find(key);
  return p ? p->truth() : fallback;
}
int64_t pyround(double v) {
  if (!std::isfinite(v) || v < double(INT64_MIN) || v >= double(INT64_MAX))
    throw Error("ValueError",
                "Cannot convert nonfinite or oversized frame count to integer");
  double floor = std::floor(v), fraction = v - floor;
  if (fraction > .5 || (fraction == .5 && std::fmod(floor, 2.) != 0))
    floor += 1.;
  return int64_t(floor);
}
void pulse(Value &ui, const std::string &name, double now) {
  if (!ui.find("pulse"))
    ui.set("pulse", Value::object());
  ui.find("pulse")->set(name, Value::floating(now));
}
void toggle(Value &ui, const char *key, bool fallback) {
  ui.set(key, Value::logical(!flag(ui, key, fallback)));
}
void frame(Value &ui, int64_t value, int64_t count) {
  ui.set("frame_cursor", Value::integer(std::to_string(std::max<int64_t>(
                             0, std::min<int64_t>(value, count - 1)))));
  ui.set("manual_seek", Value::logical(true));
}
void clear(Value &ui, double now) {
  pulse(ui, "ghost_clear", now);
  ui.set("ghosts", Value::array());
  ui.set("ghost_frame_set", Value::array());
  ui.set(
      "last_ghost_sample_frame",
      Value::integer(std::to_string(int64_t(getnum(ui, "frame_cursor", 0)))));
}
} // namespace
void view_ui_slider(Value &ui, bool ghost, const Value &rect, double x,
                    int64_t count) {
  if (!ghost && count <= 1) {
    ui.set("frame_cursor", Value::integer("0"));
    return;
  }
  double ratio = std::clamp((x - number(rect.items.at(0))) /
                                std::max(1., number(rect.items.at(2))),
                            0., 1.);
  if (ghost)
    ui.set("ghost_interval_seconds", Value::floating(5. * ratio));
  else
    frame(ui, pyround(ratio * (count - 1)), count);
}
void view_ui_control(Value &ui, const std::string &name, const Value &control,
                     double x, int64_t count, double fps, double now) {
  int64_t cursor = getnum(ui, "frame_cursor", 0),
          second = std::max<int64_t>(1, pyround(fps));
  if (name == "play") {
    pulse(ui, name, now);
    toggle(ui, "paused", true);
  } else if (name == "reset") {
    pulse(ui, name, now);
    frame(ui, 0, count);
  } else if (name == "seek_back" || name == "seek_forward") {
    pulse(ui, name, now);
    frame(ui, cursor + (name == "seek_back" ? -second : second), count);
  } else if (name == "frame_slider" || name == "ghost_interval_slider") {
    ui.set("drag", Value::string(name));
    view_ui_slider(ui, name == "ghost_interval_slider", *control.find("rect"),
                   x, count);
  } else if (name == "camera_lock") {
    pulse(ui, name, now);
    toggle(ui, "lock_camera", true);
  } else if (name == "ghost_toggle") {
    pulse(ui, name, now);
    toggle(ui, "ghost_enabled", false);
  } else if (name == "ghost_clear")
    clear(ui, now);
  else if (name == "snapshot" || name == "record") {
    pulse(ui, name, now);
    ui.set(name == "snapshot" ? "snapshot_requested"
                              : "record_toggle_requested",
           Value::logical(true));
  } else if ((name == "source" || name == "robot" || name == "ground") &&
             flag(control, "available"))
    toggle(ui, control.find("key")->text.c_str(), false);
}
void view_ui_key(Value &ui, int key, int action, int mods, int64_t count,
                 double fps, double now) {
  if (action != 1 && action != 2)
    return;
  if ((mods & 2) && action == 1 && (key == 'P' || key == 'V')) {
    view_ui_control(ui, key == 'P' ? "snapshot" : "record", {}, 0, count, fps,
                    now);
    return;
  }
  if (key == ' ')
    view_ui_control(ui, "play", {}, 0, count, fps, now);
  else if (key == 'R')
    view_ui_control(ui, "reset", {}, 0, count, fps, now);
  else if (key == 'A' || key == 'D') {
    pulse(ui, key == 'A' ? "step_back" : "step_forward", now);
    frame(ui, int64_t(getnum(ui, "frame_cursor", 0)) + (key == 'A' ? -1 : 1),
          count);
  } else if (key == 'Q' || key == 'E')
    view_ui_control(ui, key == 'Q' ? "seek_back" : "seek_forward", {}, 0, count,
                    fps, now);
  else if (action == 1 && (key == 'G' || key == 'C' || key == 'F'))
    view_ui_control(ui,
                    key == 'G'   ? "ghost_toggle"
                    : key == 'C' ? "ghost_clear"
                                 : "camera_lock",
                    {}, 0, count, fps, now);
  else if (key == '[' || key == ']')
    ui.set("speed",
           Value::floating(std::clamp(
               key == '[' ? getnum(ui, "speed", 1) / 1.25
                          : getnum(ui, "speed", 1) * 1.25,
               getnum(ui, "speed_min", .1), getnum(ui, "speed_max", 4))));
}
void view_ui_ghost_sample(Value &ui, int64_t current, double fps,
                          const Value &qpos) {
  if (!flag(ui, "ghost_enabled") || flag(ui, "paused", true))
    return;
  double seconds = std::clamp(getnum(ui, "ghost_interval_seconds", 1), 0., 5.);
  int64_t interval =
      std::max<int64_t>(1, pyround(seconds * std::max(fps, 1e-6)));
  auto last = ui.find("last_ghost_sample_frame");
  if (last && last->kind != Value::Kind::Null &&
      std::abs(current - int64_t(number(*last))) < interval)
    return;
  if (!ui.find("ghost_frame_set"))
    ui.set("ghost_frame_set", Value::array());
  auto &seen = *ui.find("ghost_frame_set");
  for (auto &v : seen.items)
    if (int64_t(number(v)) == current) {
      ui.set("last_ghost_sample_frame",
             Value::integer(std::to_string(current)));
      return;
    }
  if (!ui.find("ghosts"))
    ui.set("ghosts", Value::array());
  auto item = Value::object();
  item.set("frame", Value::integer(std::to_string(current)));
  item.set("qpos", qpos);
  ui.find("ghosts")->items.push_back(item);
  ui.find("ghost_frame_set")
      ->items.push_back(Value::integer(std::to_string(current)));
  ui.set("last_ghost_sample_frame", Value::integer(std::to_string(current)));
}

int64_t view_ui_begin_tick(Value &ui, Value &timing, const Value &options,
                           int64_t count, double fps, double now, bool back,
                           bool forward) {
  double elapsed_wall =
      std::clamp(now - getnum(timing, "last_frame_time", now), 0., .25);
  timing.set("last_frame_time", Value::floating(now));
  auto clamp_frame = [&](int64_t n) {
    return std::max<int64_t>(0, std::min<int64_t>(n, count - 1));
  };
  int64_t cursor = clamp_frame(getnum(ui, "frame_cursor", 0));
  int direction = 0;
  if (back) {
    --direction;
    pulse(ui, "seek_back", now);
  }
  if (forward) {
    ++direction;
    pulse(ui, "seek_forward", now);
  }
  bool manual = flag(ui, "manual_seek");
  ui.entries.erase(
      std::remove_if(ui.entries.begin(), ui.entries.end(),
                     [](const auto &e) { return e.first == "manual_seek"; }),
      ui.entries.end());
  if (direction != 0 && getnum(options, "seek_hold_speed", 4) > 0.) {
    double elapsed =
        std::clamp(now - getnum(timing, "hold_last", now), 0., .25);
    timing.set("hold_last", Value::floating(now));
    double accum =
        getnum(timing, "hold_accum", 0) +
        direction * fps * getnum(options, "seek_hold_speed", 4) * elapsed;
    if (!std::isfinite(accum) || std::abs(accum) >= double(INT64_MAX))
      throw Error("ValueError", "Invalid held-seek frame accumulation");
    int64_t steps = accum;
    if (steps) {
      accum -= steps;
      cursor = clamp_frame(cursor + steps);
      ui.set("frame_cursor", Value::integer(std::to_string(cursor)));
    }
    timing.set("hold_accum", Value::floating(accum));
    manual = true;
  } else {
    timing.set("hold_last", Value::floating(now));
    timing.set("hold_accum", Value::floating(0.));
  }
  double accum = getnum(timing, "playback_accum", 0);
  if (manual) {
    accum = 0.;
    cursor = clamp_frame(getnum(ui, "frame_cursor", 0));
  } else if (flag(ui, "paused", true))
    accum = 0.;
  else if (flag(options, "rate_limit", true)) {
    accum += elapsed_wall * std::max(fps, 1e-6) *
             std::max(.1, getnum(ui, "speed", 1));
    if (!std::isfinite(accum) || std::abs(accum) >= double(INT64_MAX))
      throw Error("ValueError", "Invalid playback frame accumulation");
    int64_t steps = accum;
    if (steps > 0) {
      accum -= steps;
      cursor += steps;
      if (cursor >= count) {
        if (flag(options, "loop", true))
          cursor %= std::max<int64_t>(1, count);
        else {
          cursor = count - 1;
          ui.set("paused", Value::logical(true));
          accum = 0.;
        }
      }
      ui.set("frame_cursor", Value::integer(std::to_string(cursor)));
    }
  }
  timing.set("playback_accum", Value::floating(accum));
  return cursor;
}
void view_ui_end_tick(Value &ui, const Value &options, int64_t count) {
  if (flag(ui, "paused", true) || flag(options, "rate_limit", true))
    return;
  int64_t cursor = getnum(ui, "frame_cursor", 0);
  ++cursor;
  if (cursor >= count) {
    if (flag(options, "loop", true))
      cursor = 0;
    else {
      cursor = count - 1;
      ui.set("paused", Value::logical(true));
    }
  }
  ui.set("frame_cursor", Value::integer(std::to_string(cursor)));
}
} // namespace umr
