#include "umr/slots.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <fstream>
#include <sstream>
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  char error[4096];
  auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (!m)
    throw std::runtime_error(error);
  std::ifstream f(argv[2]);
  std::ostringstream text;
  text << f.rdbuf();
  auto config = umr::parse_json(text.str());
  auto slots = umr::load_slots(argv[3], argv[4], argv[5]);
  auto result = umr::bind_robot_slots(m, config, slots.points, "smplx");
  umr::Cache out;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array(dtype, shape, false, std::move(b)));
  };
  add("geom", result.geom_ids, "<i4", {result.geom_ids.size()});
  add("pos", result.positions, "<f4", {result.positions.size(), 3});
  add("normal", result.normals, "<f4", {result.normals.size(), 3});
  add("slots", slots.points, "<f4", {slots.points.size(), 3});
  auto reference = umr::robot_reference_normals(m, config, result, "smplx");
  add("reference_normals", reference, "<f4", {reference.size(), 3});
  umr::save_cache(argv[6], out);
  mj_deleteModel(m);
}
