#include "umr/robot_mesh.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <map>
template <class T> std::vector<T> values(const umr::Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  char error[4096];
  auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (!m)
    throw std::runtime_error(error);
  auto *d = mj_makeData(m);
  std::map<std::string, umr::Array> a;
  for (auto &[k, v] : umr::load_cache(argv[2]))
    a[k] = v;
  auto q = values<double>(a.at("qpos"));
  std::copy(q.begin(), q.end(), d->qpos);
  mj_forward(m, d);
  auto geoms = umr::surface_geoms(m, "auto");
  auto mesh = umr::collect_root_mesh(m, d, geoms, umr::Value::string(argv[4]));
  auto trans = values<float>(a.at("transform"));
  std::array<float, 9> transform;
  std::copy(trans.begin(), trans.end(), transform.begin());
  auto binding = umr::bind_robot_mesh(
      m, d, mesh, values<umr::Float3>(a.at("points")), transform, 24, true);
  umr::Cache out;
  auto add = [&](const std::string &key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array(dtype, shape, false, std::move(b)));
  };
  add("root_vertices", mesh.mesh.vertices, "<f4",
      {mesh.mesh.vertices.size(), 3});
  add("root_faces", mesh.mesh.faces, "<i4", {mesh.mesh.faces.size(), 3});
  add("face_geoms", mesh.face_geoms, "<i4", {mesh.face_geoms.size()});
  add("geom_ids", binding.geom_ids, "<i4", {binding.geom_ids.size()});
  add("local_pos", binding.positions, "<f4", {binding.positions.size(), 3});
  add("local_normals", binding.normals, "<f4", {binding.normals.size(), 3});
  for (int geom : geoms) {
    auto local = umr::geom_local_mesh(m, geom);
    add("vertices" + std::to_string(geom), local.vertices, "<f4",
        {local.vertices.size(), 3});
    add("faces" + std::to_string(geom), local.faces, "<i4",
        {local.faces.size(), 3});
  }
  umr::save_cache(argv[3], out);
  mj_deleteData(d);
  mj_deleteModel(m);
}
