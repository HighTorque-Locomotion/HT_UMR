#include "umr/character_surface.hpp"
#include <ATen/Parallel.h>
#include <cstring>
#include <iostream>
template <class T>
umr::Array array(const std::vector<T> &v, const char *dtype,
                 std::vector<size_t> shape) {
  std::vector<std::byte> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return umr::make_array(dtype, shape, false, std::move(bytes));
}
int main(int argc, char **argv) try {
  if (argc != 6)
    return 2;
  at::set_num_threads(1);
  bool convert = std::stoi(argv[5]);
  auto s = umr::character_surface(argv[1], "body:pelvis", "auto", convert);
  auto input = umr::load_cache(argv[3]);
  std::vector<umr::Float3> slots, vectors;
  for (auto &[key, a] : input) {
    auto tensor = umr::array_tensor(a).contiguous();
    auto &v = key == "slots" ? slots : vectors;
    v.resize(tensor.size(0));
    std::memcpy(v.data(), tensor.data_ptr<float>(), v.size() * sizeof(v[0]));
  }
  auto binding = umr::bind_character(s, slots, 24, convert);
  auto motion = umr::read_character_motion(argv[2]);
  auto transforms = umr::character_transforms(
      umr::read_character_skeleton(argv[1]), motion.frames);
  umr::Cache out;
  for (auto &[k, v] : umr::character_surface_arrays(s))
    out.emplace_back("template/" + k, v);
  for (auto &[k, v] : umr::character_binding_arrays(binding))
    out.emplace_back("binding/" + k, v);
  size_t n = slots.size(), frames = motion.frames.size(0);
  auto &p = binding.projection;
  out.emplace_back("projection/face_ids", array(p.face_ids, "<i4", {n}));
  out.emplace_back("projection/bary", array(p.bary, "<f4", {n, 3}));
  out.emplace_back("projection/closest_points", array(p.points, "<f4", {n, 3}));
  out.emplace_back("projection/closest_normals",
                   array(p.normals, "<f4", {n, 3}));
  out.emplace_back("projection/errors", array(p.errors, "<f4", {n}));
  auto world = umr::character_world_slots(binding, transforms, convert);
  auto target =
      umr::character_normal_targets(binding, transforms, vectors, convert);
  out.emplace_back("world_points", array(world.points, "<f4", {frames, n, 3}));
  out.emplace_back("world_normals",
                   array(world.normals, "<f4", {frames, n, 3}));
  out.emplace_back("normal_targets", array(target, "<f4", {frames, n, 3}));
  umr::save_cache(argv[4], out);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
