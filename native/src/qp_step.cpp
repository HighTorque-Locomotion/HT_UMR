#include "umr/qp_step.hpp"
#include "umr/numerics.hpp"
#include "umr/profile.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <optional>
extern "C" int pack_constraints(int, int, int, const double *, const double *,
                                const double *, const double *, const uint8_t *,
                                const int32_t *, const int32_t *,
                                const double *, int, int, int32_t *, int32_t *,
                                double *, double *) noexcept;
namespace umr {
QpStepResult solve_qp_step(const QpStepInput &in) {
  ProfileStage total_profile("qp_step_total");
  std::optional<ProfileStage> assembly_profile;
  assembly_profile.emplace("qp_assembly");
  size_t n = in.variables, m = in.inequality_bounds.size();
  if (n > INT_MAX || m > INT_MAX || in.rows > size_t(PTRDIFF_MAX))
    throw Error("ValueError", "QP dimensions exceed supported index range");
  if (in.rows && n > SIZE_MAX / in.rows)
    throw Error("ValueError", "QP matrix size overflow");
  if (in.jacobian.size() != in.rows * n || in.residual.size() != in.rows ||
      in.lower.size() != n || in.upper.size() != n ||
      in.inequality_matrix.size() != m * n)
    throw Error("ValueError", "QP input shape mismatch");
  std::vector<double> lower = in.lower, upper = in.upper, soft;
  if (in.soft_costs) {
    soft = *in.soft_costs;
    if (soft.size() != m)
      throw Error("ValueError", "QP soft-cost length mismatch");
    for (auto &v : soft)
      if (v <= 0.)
        v = 0.;
  } else
    soft.assign(m, in.soft_cost > 0. ? in.soft_cost : 0.);
  for (size_t i = 0; i < n; ++i)
    if (std::isfinite(lower[i]) && std::isfinite(upper[i]) &&
        upper[i] <= lower[i]) {
      double center = 0.5 * (lower[i] + upper[i]);
      lower[i] = center - 1e-12;
      upper[i] = center + 1e-12;
    }
  MatrixView j{in.jacobian.data(), in.rows, n, ptrdiff_t(n), 1};
  auto gram = matmul(j.transpose(), j);
  if (in.damping > 0.)
    for (size_t i = 0; i < n; ++i)
      for (size_t k = 0; k < n; ++k)
        gram[i * n + k] += in.damping * (i == k ? 1. : 0.);
  auto q = matmul(j.transpose(), {in.residual.data(), in.rows, 1, 1, 1});
  std::vector<uint8_t> mask(m);
  size_t ns = 0;
  for (size_t i = 0; i < m; ++i) {
    mask[i] = soft[i] > 0.;
    ns += mask[i];
  }
  size_t total = n + ns;
  std::vector<double> slack_costs;
  for (size_t i = 0; i < m; ++i)
    if (mask[i])
      slack_costs.push_back(soft[i]);
  q.resize(total, 0.);
  QpProblem p;
  p.q = std::move(q);
  p.p.rows = total;
  p.p.cols = total;
  p.p.colptr.reserve(total + 1);
  for (size_t col = 0; col < total; ++col) {
    p.p.colptr.push_back(p.p.values.size());
    if (col < n) {
      for (size_t row = 0; row <= col; ++row) {
        double v = gram[row * n + col];
        if (v != 0.) {
          p.p.rowval.push_back(row);
          p.p.values.push_back(v);
        }
      }
    } else {
      double v = slack_costs[col - n];
      if (v != 0.) {
        p.p.rowval.push_back(col);
        p.p.values.push_back(v);
      }
    }
  }
  p.p.colptr.push_back(p.p.values.size());
  std::vector<L2Group> groups;
  if (in.global_step_size && std::isfinite(*in.global_step_size)) {
    if (*in.global_step_size <= 0.)
      throw Error("ValueError",
                  "global_step_size must be positive for l2 step limit");
    std::vector<int32_t> ids;
    if (in.global_dof_ids)
      ids = *in.global_dof_ids;
    else {
      ids.resize(n);
      std::iota(ids.begin(), ids.end(), 0);
    }
    if (!ids.empty())
      groups.push_back(
          {std::move(ids), *in.global_step_size, "global_step_size"});
  }
  for (auto &g : in.groups) {
    if (!std::isfinite(g.radius))
      continue;
    if (g.radius <= 0.)
      throw Error("ValueError",
                  g.label + " must be positive for l2 step limit");
    if (!g.ids.empty())
      groups.push_back(g);
  }
  std::vector<int32_t> offsets{0}, ids;
  std::vector<double> radii;
  for (auto &g : groups) {
    auto before = ids.size();
    for (auto id : g.ids)
      if (id >= 0 && size_t(id) < n)
        ids.push_back(id);
    if (ids.size() > before) {
      if (ids.size() > INT_MAX)
        throw Error("ValueError", "Too many cone indices");
      offsets.push_back(ids.size());
      radii.push_back(g.radius);
    }
  }
  size_t finite = 0;
  for (auto v : upper)
    finite += std::isfinite(v);
  for (auto v : lower)
    finite += std::isfinite(v);
  size_t linear = finite + ns + m;
  size_t rows = linear + ids.size() + radii.size();
  size_t nnz = finite + 2 * ns + ids.size();
  for (double v : in.inequality_matrix)
    nnz += v != 0.;
  if (total > INT_MAX || rows > INT_MAX || nnz > INT_MAX)
    throw Error("ValueError", "QP constraint index overflow");
  p.a.rows = rows;
  p.a.cols = total;
  p.a.values.resize(nnz);
  p.b.resize(rows);
  std::vector<int32_t> colptr(total + 1), indices(nnz);
  int status = pack_constraints(
      n, m, radii.size(), lower.data(), upper.data(),
      in.inequality_matrix.data(), in.inequality_bounds.data(), mask.data(),
      offsets.data(), ids.data(), radii.data(), rows, nnz, colptr.data(),
      indices.data(), p.a.values.data(), p.b.data());
  if (status)
    throw Error("RuntimeError",
                "Native CSC packing failed: " + std::to_string(status));
  p.a.colptr.assign(colptr.begin(), colptr.end());
  p.a.rowval.assign(indices.begin(), indices.end());
  if (linear)
    p.cones.push_back({1, linear, 0.});
  for (size_t g = 0; g < radii.size(); ++g)
    p.cones.push_back({2, size_t(offsets[g + 1] - offsets[g]) + 1, 0.});
  auto settings = Value::object();
  settings.set("verbose", Value::logical(false));
  SolverResult result;
  // This entrypoint constructs only default settings with verbose=False;
  // dimensions include soft slacks, exactly as the original selector does.
  bool core = in.legacy_core && p.p.rows <= 35 &&
              std::all_of(p.cones.begin(), p.cones.end(), [](const Cone &c) {
                return c.kind == 1 || c.kind == 2;
              });
  assembly_profile.reset();
  if (core) {
    ProfileStage legacy_profile("qp_legacy_core");
    result = solve_legacy_core(p);
  } else {
    std::optional<ProfileStage> initialize_profile;
    initialize_profile.emplace("qp_solver_initialize");
    Solver solver(p.p, p.q, p.a, p.b, p.cones, settings);
    initialize_profile.reset();
    {
      ProfileStage solve_profile("qp_solver_solve");
      result = solver.solve();
    }
  }
  if (result.status != "Solved" && result.status != "AlmostSolved")
    throw Error("RuntimeError",
                "Clarabel QP failed with status=" + result.status);
  std::vector<double> dq(result.x.begin(), result.x.begin() + n);
  for (size_t i = 0; i < n; ++i) {
    if (std::isnan(lower[i]) || std::isnan(upper[i]))
      dq[i] = NAN;
    else {
      if (dq[i] < lower[i])
        dq[i] = lower[i];
      if (dq[i] > upper[i])
        dq[i] = upper[i];
    }
  }
  return {std::move(dq), std::move(result), std::move(p)};
}
} // namespace umr
