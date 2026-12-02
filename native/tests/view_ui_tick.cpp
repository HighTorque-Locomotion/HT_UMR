#include "umr/view_ui_state.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto r = umr::parse_json(text), ui = *r.find("ui"),
       timing = *r.find("timing"), options = *r.find("options");
  auto num = [](const umr::Value &v) {
    return v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
  };
  auto states = umr::Value::array();
  for (auto &e : r.find("events")->items) {
    if (auto patch = e.find("patch"))
      for (auto &[k, v] : patch->entries)
        ui.set(k, v);
    auto cursor = umr::view_ui_begin_tick(
        ui, timing, options, num(*r.find("frame_count")), num(*r.find("fps")),
        num(*e.find("now")), e.find("back")->truth(),
        e.find("forward")->truth());
    auto row = umr::Value::object();
    row.set("render_cursor", umr::Value::integer(std::to_string(cursor)));
    umr::view_ui_end_tick(ui, options, num(*r.find("frame_count")));
    row.set("ui", ui);
    row.set("timing", timing);
    states.items.push_back(row);
  }
  std::ofstream out(argv[2]);
  out << states.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
