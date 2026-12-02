#include "umr/view_ui_panel.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  std::string text{std::istreambuf_iterator<char>(in), {}};
  auto r = umr::parse_json(text), ui = *r.find("ui");
  auto num = [](const umr::Value &v) {
    return v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
  };
  auto p = umr::make_view_ui_panel(
      ui, num(*r.find("width")), num(*r.find("height")),
      num(*r.find("panel_width")), num(*r.find("frame_count")),
      r.find("source_available")->truth(), num(*r.find("now")));
  auto result = umr::Value::object();
  result.set("ui", ui);
  result.set("controls", p.controls);
  result.set("commands", p.commands);
  std::ofstream out(argv[2]);
  out << result.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
