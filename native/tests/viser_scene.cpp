#include "umr/viser_scene.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
int main(int argc, char **argv) try {
  if (argc != 3 && argc != 4)
    return 2;
  char error[4096];
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
      mj_loadXML(argv[1], nullptr, error, sizeof(error)), mj_deleteModel);
  if (!m)
    throw umr::Error("ValueError", error);
  std::unique_ptr<mjData, decltype(&mj_deleteData)> d(mj_makeData(m.get()),
                                                      mj_deleteData);
  mj_forward(m.get(), d.get());
  umr::ViserScene scene;
  scene.node("FrameMessage", "/world", scene.defaults("FrameMessage"));
  scene.add_model(m.get(), d.get());
  auto root = umr::Value::object();
  root.set("messages", scene.messages);
  auto buffers = umr::Value::array();
  for (auto &b : scene.buffers) {
    std::string hex;
    for (auto c : b) {
      auto v = std::to_integer<unsigned char>(c);
      hex += "0123456789abcdef"[v >> 4];
      hex += "0123456789abcdef"[v & 15];
    }
    buffers.items.push_back(umr::Value::string(hex));
  }
  root.set("buffers", buffers);
  if (argc == 4) {
    auto fields = umr::load_cache(argv[3]);
    umr::Array q;
    for (auto &[key, a] : fields)
      if (key == "qpos")
        q = a;
    if (q.dtype != "<f8" || q.fortran || q.shape.size() != 2 ||
        q.shape[1] != size_t(m->nq))
      return 2;
    auto frames = umr::Value::array();
    for (size_t i = 0; i < q.shape[0]; ++i) {
      std::memcpy(d->qpos, q.data + i * q.shape[1] * 8, q.shape[1] * 8);
      mj_forward(m.get(), d.get());
      scene.messages = umr::Value::array();
      scene.update_bodies(d.get());
      frames.items.push_back(scene.messages);
    }
    root.set("frames", frames);
  }
  std::ofstream out(argv[2]);
  out << root.json();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
