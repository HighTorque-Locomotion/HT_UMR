#include "umr/view_ui_state.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto request = umr::parse_json(text), ui = *request.find("ui");
  auto num = [](const umr::Value &v) {
    return v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
  };
  int64_t count = num(*request.find("frame_count"));
  double fps = num(*request.find("fps"));
  auto states = umr::Value::array();
  for (auto &event : request.find("events")->items) {
    auto kind = event.find("kind")->text;
    double now = num(*event.find("now"));
    if (kind == "key")
      umr::view_ui_key(ui, num(*event.find("key")), num(*event.find("action")),
                       num(*event.find("mods")), count, fps, now);
    else if (kind == "control")
      umr::view_ui_control(ui, event.find("name")->text, *event.find("control"),
                           num(*event.find("x")), count, fps, now);
    else if (kind == "ghost")
      umr::view_ui_ghost_sample(ui, num(*event.find("frame")), fps,
                                *event.find("qpos"));
    states.items.push_back(ui);
  }
  std::ofstream out(argv[2]);
  out << states.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
