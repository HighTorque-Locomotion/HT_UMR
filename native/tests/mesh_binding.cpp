#include "umr/mesh_binding.hpp"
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
  auto out = umr::bind_points_to_mesh(values<umr::Float3>(a.at("points")),
                                      values<umr::Float3>(a.at("vertices")),
                                      values<umr::Face>(a.at("faces")));
  umr::Cache result;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    result.emplace_back(key,
                        umr::make_array(dtype, shape, false, std::move(b)));
  };
  size_t n = out.face_ids.size();
  add("face_ids", out.face_ids, "<i4", {n});
  add("bary", out.bary, "<f4", {n, 3});
  add("closest_points", out.points, "<f4", {n, 3});
  add("closest_normals", out.normals, "<f4", {n, 3});
  add("errors", out.errors, "<f4", {n});
  umr::save_cache(argv[2], result);
}
