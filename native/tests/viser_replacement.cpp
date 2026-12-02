#include "umr/viser_scene.hpp"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  std::ifstream input(argv[1]);
  std::string text((std::istreambuf_iterator<char>(input)), {});
  auto ops = umr::parse_json(text);
  umr::ViserScene scene;
  for (auto &op : ops.items) {
    std::array<double, 3> p;
    std::array<double, 4> q;
    auto number = [](const umr::Value &v) {
      return v.kind == umr::Value::Kind::Float ? v.real : std::stod(v.text);
    };
    for (int i = 0; i < 3; ++i)
      p[i] = number(op.find("position")->items[i]);
    for (int i = 0; i < 4; ++i)
      q[i] = number(op.find("wxyz")->items[i]);
    scene.node("FrameMessage", op.find("name")->text,
               scene.defaults("FrameMessage"), p, q);
  }
  auto out = umr::Value::object(), purges = umr::Value::array();
  out.set("messages", scene.messages);
  for (auto &[i, name] : scene.replacement_purges) {
    auto x = umr::Value::array();
    x.items = {umr::Value::integer(std::to_string(i)),
               umr::Value::string("scene"), umr::Value::string(name)};
    purges.items.push_back(x);
  }
  out.set("purges", purges);
  std::ofstream(argv[2]) << out.json() << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
