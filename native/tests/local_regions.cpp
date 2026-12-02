#include "umr/local_regions.hpp"
#include <cstring>
#include <fstream>
#include <sstream>
int main(int argc, char **argv) {
  if (argc == 1) {
    umr::LocalRegions region;
    region.parts.assign(20, 1);
    for (int changes : {0, 10, 11}) {
      std::vector<int> labels(20, 1);
      std::fill_n(labels.begin(), changes, 2);
      auto before = labels;
      try {
        auto report = umr::calibrate_region_labels(labels, region);
        if (changes > 10 || labels != region.parts ||
            report.find("count")->text != std::to_string(changes))
          return 3;
      } catch (const umr::Error &error) {
        if (changes <= 10 || error.category != "ValueError" || labels != before)
          return 4;
      }
    }
    std::vector<int> wrong(19, 1);
    try {
      umr::calibrate_region_labels(wrong, region);
      return 5;
    } catch (const umr::Error &error) {
      if (error.category != "AssertionError")
        return 6;
    }
    return 0;
  }
  if (argc != 7)
    return 2;
  char error[4096];
  auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (!m)
    throw std::runtime_error(error);
  std::ifstream f(argv[2]);
  std::ostringstream s;
  s << f.rdbuf();
  auto config = umr::parse_json(s.str());
  auto input = umr::load_slots(argv[3], argv[4], "reconstructed_slots");
  auto slots = umr::bind_robot_slots(m, config, input.points, "smplx");
  auto r = umr::load_local_regions(argv[5]);
  auto audit = umr::apply_local_regions(m, config, "smplx", slots, r);
  umr::Cache out;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array(dtype, shape, false, std::move(b)));
  };
  add("geom", slots.geom_ids, "<i4", {slots.geom_ids.size()});
  add("pos", slots.positions, "<f4", {slots.positions.size(), 3});
  add("normal", slots.normals, "<f4", {slots.normals.size(), 3});
  add("root_points", slots.root_points, "<f4", {slots.root_points.size(), 3});
  add("world", audit.world, "<f8", {audit.world.size(), 3});
  add("qpos", audit.qpos, "<f8", {audit.qpos.size()});
  add("error", std::vector<double>{audit.maximum_error}, "<f8", {});
  umr::save_cache(argv[6], out);
  mj_deleteModel(m);
}
