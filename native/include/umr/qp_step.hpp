#pragma once
#include "umr/solver.hpp"
#include <optional>
namespace umr {
struct L2Group {
  std::vector<int32_t> ids;
  double radius;
  std::string label;
};
struct QpStepInput {
  bool legacy_core = false;
  size_t rows = 0, variables = 0;
  std::vector<double> jacobian, residual, lower, upper, inequality_matrix,
      inequality_bounds;
  double damping = 0, soft_cost = 0;
  std::optional<std::vector<double>> soft_costs;
  std::optional<double> global_step_size;
  std::optional<std::vector<int32_t>> global_dof_ids;
  std::vector<L2Group> groups;
};
struct QpProblem {
  CscMatrix p, a;
  std::vector<double> q, b;
  std::vector<Cone> cones;
};
struct QpStepResult {
  std::vector<double> dq;
  SolverResult solution;
  QpProblem problem;
};
SolverResult solve_legacy_core(const QpProblem &);
QpStepResult solve_qp_step(const QpStepInput &input);
} // namespace umr
