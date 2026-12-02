#include "umr/viser_playback.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  auto request =
      umr::parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  auto state = *request.find("state"), timing = umr::initial_viser_timing(0.);
  auto output = umr::Value::array();
  std::string label = "Play (Space)";
  for (auto &event : request.find("events")->items) {
    for (auto &[k, v] : event.find("patch")->entries)
      state.set(k, v);
    auto tick = umr::begin_viser_tick(
        state, timing, std::stoll(request.find("count")->text),
        request.find("fps")->real, request.find("rate_limit")->truth(),
        event.find("now")->real);
    if (tick.frame)
      state.set("frame", umr::Value::integer(std::to_string(*tick.frame)));
    if (tick.stopped_playing)
      label = "Play (Space)";
    umr::end_viser_tick(timing, tick, event.find("after")->real);
    auto row = umr::Value::object();
    row.set("state", state);
    row.set("timing", timing);
    row.set("wait", umr::Value::floating(tick.wait));
    row.set("frame", tick.frame
                         ? umr::Value::integer(std::to_string(*tick.frame))
                         : umr::Value{});
    row.set("label", umr::Value::string(label));
    output.items.push_back(row);
  }
  std::ofstream out(argv[2]);
  out << output.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
