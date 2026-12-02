#include "umr/lafan.hpp"
#include "umr/value.hpp"
#include <fstream>
int main(int argc, char **argv) try {
  if (argc != 3)
    return 2;
  auto data = umr::read_lafan_motion(argv[1]);
  umr::save_cache(argv[2], data.arrays);
  umr::save_cache(std::string(argv[2]) + ".poses.npz",
                  {{"poses64", umr::lafan_smpl_pose(data)}});
  auto report = umr::Value::object(), names = umr::Value::array();
  for (auto &s : data.names)
    names.items.push_back(umr::Value::string(s));
  report.set("bones", names);
  report.set("frames", umr::Value::integer(std::to_string(data.frames)));
  std::ofstream(std::string(argv[2]) + ".json") << report.json();
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
