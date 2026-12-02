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
Value vec(ViserPoint a) {
  auto v = Value::array();
  for (auto x : a)
    v.items.push_back(Value::floating(x));
  return v;
}
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream in(argv[1]);
  auto v = parse_json(std::string{std::istreambuf_iterator<char>(in), {}});
  ViserCameraState c;
  c.initial_lookat = point(*v.find("lookat"));
  c.initial_position = viser_camera_position(
      c.initial_lookat, number(*v.find("distance")), number(*v.find("azimuth")),
      number(*v.find("elevation")));
  c.target = c.anchor = c.initial_lookat;
  c.mode = v.find("mode")->text;
  c.smooth = number(*v.find("smooth"));
  c.follow = v.find("follow")->truth();
  auto rows = Value::array();
  for (auto &e : v.find("events")->items) {
    if (auto client = e.find("client")) {
      if (client->kind == Value::Kind::Null) {
        c.client_position.reset();
        c.client_lookat.reset();
        c.client_up.reset();
      } else {
        c.client_position = point(*client->find("position"));
        c.client_lookat = point(*client->find("look_at"));
        c.client_up = point(*client->find("up_direction"));
      }
    }
    if (auto toggle = e.find("toggle"); toggle && toggle->truth())
      c.toggle_follow();
    auto goal = e.find("goal");
    auto output = c.draw(goal && goal->kind != Value::Kind::Null
                             ? std::optional<ViserPoint>(point(*goal))
                             : std::nullopt,
                         e.find("reset")->truth());
    auto row = Value::object();
    row.set("position", vec(c.initial_position));
    row.set("target", vec(c.target));
    row.set("anchor", vec(c.anchor));
    row.set("offset", vec(c.offset));
    row.set("world", vec(output));
    row.set("follow", Value::logical(c.follow));
    if (c.client_position) {
      auto client = Value::object();
      client.set("position", vec(*c.client_position));
      client.set("look_at", vec(*c.client_lookat));
      client.set("up_direction", vec(*c.client_up));
      row.set("client", client);
    } else
      row.set("client", {});
    rows.items.push_back(row);
  }
  std::ofstream out(argv[2]);
  out << rows.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
