#pragma once
#include <mujoco/mujoco.h>
#include <optional>
#include <vector>
namespace umr {
struct JointLimit {
  int joint_id, dof_id, qpos_id;
  double lower, upper;
};
struct DofBox {
  int dof_id;
  double maximum;
};
struct StepBounds {
  std::vector<double> lower, upper;
};
StepBounds step_bounds(const mjModel *, const std::vector<double> &qpos,
                       double maximum, const std::vector<JointLimit> &,
                       bool box, const std::optional<std::vector<int>> &ids,
                       const std::vector<DofBox> &);
std::vector<double> clamp_joint_ranges(const mjModel *, std::vector<double>,
                                       const std::vector<JointLimit> &);
struct GroundSelection {
  std::vector<int> ids;
  std::vector<double> z;
};
GroundSelection ground_penetration_slots(const std::vector<double> &,
                                         const std::vector<int> &, int maximum,
                                         double threshold, double margin);
} // namespace umr
