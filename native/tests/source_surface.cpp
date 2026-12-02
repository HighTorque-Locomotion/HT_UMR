#include "umr/source_surface.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <map>
template <class T> std::vector<T> values(const umr::Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  std::map<std::string, umr::Array> a;
  for (auto &[k, v] : umr::load_cache(argv[1]))
    a[k] = v;
  umr::MeshBinding binding;
  binding.face_ids = values<int>(a.at("face_ids"));
  binding.bary = values<umr::Float3>(a.at("bary"));
  auto vertices = values<umr::Float3>(a.at("vertices"));
  auto faces = values<umr::Face>(a.at("faces"));
  auto out = umr::source_surface(vertices, faces, binding);
  auto rotations = umr::source_face_rotations(
      vertices, values<umr::Float3>(a.at("reference")), faces,
      binding.face_ids);
  umr::Cache result;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    result.emplace_back(key,
                        umr::make_array(dtype, shape, false, std::move(b)));
  };
  size_t n = binding.face_ids.size();
  auto targets = umr::source_normal_targets(
      vertices, values<umr::Float3>(a.at("reference")), faces, binding.face_ids,
      values<umr::Float3>(a.at("robot_normals")));
  add("targets", targets, "<f4", {n, 3});
  add("points", out.points, "<f4", {n, 3});
  add("normals", out.normals, "<f4", {n, 3});
  add("rotations", rotations, "<f4", {n, 3, 3});
  auto transformed =
      umr::source_to_retarget_frame(vertices, "soma", "z", vertices.size());
  auto yup =
      umr::source_to_retarget_frame(vertices, "smplx", "y", vertices.size());
  auto centered =
      umr::center_source_template(vertices, vertices, "bbox_ratio_0.37");
  add("soma", transformed, "<f4", {vertices.size(), 3});
  add("yup", yup, "<f4", {vertices.size(), 3});
  add("centered", centered.vertices, "<f4", {vertices.size(), 3});
  std::vector<umr::Float3> center{centered.center};
  add("center", center, "<f4", {3});
  umr::save_cache(argv[2], result);
}
