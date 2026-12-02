#include "umr/viser_camera.hpp"
#include <fstream>
#include <iostream>
using namespace umr;
double number(const Value &v) {
  return v.kind == Value::Kind::Float ? v.real : std::stod(v.text);
}
ViserPoint point(const Value &v) {
  return {number(v.items[0]), number(v.items[1]), number(v.items[2])};
}
template <size_t N> Value vector(std::array<double, N> a) {
  auto v = Value::array();
  for (auto x : a)
    v.items.push_back(Value::floating(x));
  return v;
}
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  auto input = parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  auto rows = Value::array();
  ViserCameraState c;
  c.client_position = ViserPoint{3, 4, 5};
  c.client_lookat = ViserPoint{0, 0, 1};
  c.client_up = ViserPoint{0, 0, 1};
  c.client_wxyz = {1, 0, 0, 0};
  for (auto &e : input.items) {
    auto row = Value::object();
    c.messages.items.clear();
    try {
      auto kind = e.find("kind")->text;
      auto v = point(*e.find("value"));
      if (kind == "position")
        c.set_client_position(v);
      else if (kind == "look_at")
        c.set_client_lookat(v);
      else
        c.set_client_up(v);
      row.set("error", {});
    } catch (const Error &error) {
      row.set("error", Value::string(error.category));
    }
    row.set("position", vector(*c.client_position));
    row.set("look_at", vector(*c.client_lookat));
    row.set("up_direction", vector(*c.client_up));
    row.set("wxyz", vector(c.client_wxyz));
    row.set("messages", c.messages);
    rows.items.push_back(row);
  }
  std::ofstream out(argv[2]);
  out << rows.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
