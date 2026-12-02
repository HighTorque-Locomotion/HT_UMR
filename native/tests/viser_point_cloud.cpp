#include "umr/viser_point_cloud.hpp"
#include <fstream>
#include <iostream>
using namespace umr;
Value dump(const std::vector<ViserEnvelope> &window) {
  auto [messages, buffers] = flatten_viser_window(window);
  auto out = Value::object();
  out.set("messages", messages);
  auto bytes = Value::array();
  for (auto &b : buffers) {
    auto v = Value::array();
    for (auto x : b)
      v.items.push_back(
          Value::integer(std::to_string(std::to_integer<unsigned char>(x))));
    bytes.items.push_back(v);
  }
  out.set("buffers", bytes);
  return out;
}
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  auto cache = load_cache(argv[1]);
  std::map<std::string, Array> fields(cache.begin(), cache.end());
  ViserScene scene;
  ViserMessageBuffer buffer;
  ViserPointCloud cloud(scene, "/world/points", fields.at("points0"),
                        fields.at("colors0"), .013,
                        std::string(argv[3]) == "true");
  std::vector<ViserEnvelope> window;
  for (auto &m : scene.messages.items) {
    auto e = m.find("type")->text == "PointCloudMessage"
                 ? cloud.creation(m)
                 : ViserEnvelope{m, {}, {}, {}};
    buffer.push(e);
    window.push_back(e);
  }
  auto rows = Value::array();
  rows.items.push_back(dump(window));
  for (int i = 1; i <= 6; ++i) {
    window.clear();
    for (auto e : {cloud.points(fields.at("points" + std::to_string(i))),
                   cloud.colors(fields.at("colors" + std::to_string(i))),
                   cloud.visible(i % 2 == 0)})
      if (e) {
        buffer.push(*e);
        window.push_back(*e);
      }
    rows.items.push_back(dump(window));
  }
  auto cursor = buffer.replay_cursor();
  auto replay = buffer.replay_window(cursor, 7);
  replay.pop_back();
  rows.items.push_back(dump(replay));
  std::ofstream out(argv[2]);
  out << rows.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
