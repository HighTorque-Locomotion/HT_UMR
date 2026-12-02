#include "umr/viser_playback.hpp"
#include <algorithm>
#include <cmath>
namespace umr {
namespace {
double number(const Value &v, const char *k) {
  auto p = v.find(k);
  return p->kind == Value::Kind::Float ? p->real : std::stod(p->text);
}
bool flag(const Value &v, const char *k) { return v.find(k)->truth(); }
void real(Value &v, const char *k, double x) { v.set(k, Value::floating(x)); }
void reset(Value &timing) {
  timing.set("was_playing", Value::logical(false));
  timing.set("scheduled_speed", {});
  real(timing, "frame_accumulator", 0);
}
} // namespace
Value initial_viser_timing(double now) {
  auto t = Value::object();
  real(t, "next_deadline", now);
  real(t, "previous_tick", now);
  reset(t);
  return t;
}
ViserPlaybackTick begin_viser_tick(Value &state, Value &timing, int64_t count,
                                   double fps, bool rate_limit, double now) {
  ViserPlaybackTick out;
  bool playing = flag(state, "playing"), recording = flag(state, "recording"),
       stopping = flag(state, "record_stopping"),
       reset_clock = flag(state, "playback_clock_reset");
  double speed = std::max(.1, number(state, "speed"));
  state.set("playback_clock_reset", Value::logical(false));
  if (reset_clock)
    reset(timing);
  if (!playing) {
    reset(timing);
    out.wait = .01;
    return out;
  }
  auto next = [&](int64_t steps, bool modulo) {
    int64_t frame = int64_t(number(state, "frame")) + steps;
    if (frame >= count) {
      if (flag(state, "loop"))
        frame = modulo ? frame % count : 0;
      else {
        frame = count - 1;
        state.set("playing", Value::logical(false));
        out.stopped_playing = true;
      }
    }
    out.frame = frame;
  };
  if (recording) {
    reset(timing);
    if (stopping) {
      out.wait = .01;
      return out;
    }
    next(1, false);
    out.wait = .001;
    return out;
  }
  if (!rate_limit) {
    next(1, false);
    out.wait = .001;
    return out;
  }
  double period = 1. / std::max(std::min(fps * speed, 60.), 1e-6);
  out.period = period;
  auto scheduled = timing.find("scheduled_speed");
  if (!flag(timing, "was_playing") || scheduled->kind == Value::Kind::Null ||
      number(timing, "scheduled_speed") != speed) {
    real(timing, "next_deadline", now + period);
    real(timing, "previous_tick", now);
    real(timing, "frame_accumulator", 0);
    timing.set("was_playing", Value::logical(true));
    real(timing, "scheduled_speed", speed);
  }
  double remaining = number(timing, "next_deadline") - now;
  if (remaining > 0) {
    out.wait = std::min(remaining, .05);
    return out;
  }
  double elapsed = std::max(0., now - number(timing, "previous_tick"));
  real(timing, "previous_tick", now);
  double accumulator =
      number(timing, "frame_accumulator") + elapsed * fps * speed;
  real(timing, "frame_accumulator", accumulator);
  double integer = accumulator + 1e-9;
  if (!std::isfinite(integer) || integer >= 0x1p63 || integer < -0x1p63)
    throw Error("OverflowError", "Viser frame accumulator outside int64");
  int64_t steps = integer;
  if (steps <= 0) {
    real(timing, "next_deadline", number(timing, "next_deadline") + period);
    return out;
  }
  real(timing, "frame_accumulator", accumulator - double(steps));
  next(steps, true);
  out.finish_deadline = true;
  return out;
}
void end_viser_tick(Value &timing, const ViserPlaybackTick &tick, double now) {
  if (!tick.finish_deadline)
    return;
  double deadline = number(timing, "next_deadline") + tick.period;
  if (deadline < now)
    deadline = now + tick.period;
  real(timing, "next_deadline", deadline);
}
} // namespace umr
