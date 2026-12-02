#pragma once
#include "umr/sparse_solve.hpp"
#include "umr/step_bounds.hpp"
namespace umr {
struct LqrOptions {
  double data = 1, velocity = 0, acceleration = 0, jerk = 0;
  bool root_translation = false;
  int anchor_start = 0, anchor_end = 0;
};
struct LqrResult {
  std::vector<double> qpos;
  SparseSystem system;
  std::vector<double> rhs;
};
LqrResult lqr_smooth(const mjModel *, const std::vector<double> &qpos,
                     size_t frames, const std::vector<int> &columns,
                     const std::vector<JointLimit> &limits, const LqrOptions &);
} // namespace umr
