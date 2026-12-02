#pragma once
#include "umr/robot_mesh.hpp"
#include <filesystem>
namespace umr {
struct SlotData {
  std::vector<Float3> points;
  std::string center_mode, name;
};
SlotData load_slots(const std::filesystem::path &, std::string name,
                    const std::string &field);
std::vector<double> robot_sample_qpos(const mjModel *, const Value &,
                                      const std::string &);
SlotTemplate bind_robot_slots(const mjModel *, const Value &config,
                              const std::vector<Float3> &points,
                              const std::string &source_type,
                              int nearest_k = 24, bool project = true);
std::vector<Float3> robot_reference_normals(const mjModel *, const Value &,
                                            const SlotTemplate &,
                                            const std::string &source_type);
} // namespace umr
