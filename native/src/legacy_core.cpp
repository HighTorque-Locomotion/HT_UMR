#include "umr/qp_step.hpp"
#include <limits>
#include <memory>
extern "C" {
void *hpx_new(size_t, size_t, const size_t *, const size_t *, const double *,
              const double *, const size_t *, const size_t *, const double *,
              const double *, size_t, const int32_t *, const size_t *);
int32_t hpx_solve(void *, double *, uint32_t *);
void hpx_free(void *);
}
namespace umr {
namespace {
template <class T> const T *data(const std::vector<T> &v) {
  // Rust's slice::from_raw_parts requires non-null even for zero-length slices.
  static const T empty{};
  return v.empty() ? &empty : v.data();
}
} // namespace
SolverResult solve_legacy_core(const QpProblem &p) {
  std::vector<int32_t> types;
  std::vector<size_t> dimensions;
  for (const auto &cone : p.cones) {
    if (cone.kind != 1 && cone.kind != 2)
      throw Error("ValueError", "Unsupported legacy core cone");
    types.push_back(cone.kind - 1);
    dimensions.push_back(cone.dimension);
  }
  std::unique_ptr<void, decltype(&hpx_free)> handle(
      hpx_new(p.p.rows, p.a.rows, data(p.p.colptr), data(p.p.rowval),
              data(p.p.values), data(p.q), data(p.a.colptr), data(p.a.rowval),
              data(p.a.values), data(p.b), types.size(), data(types),
              data(dimensions)),
      hpx_free);
  if (!handle)
    throw Error("RuntimeError", "Clarabel core constructor failed");
  SolverResult result{};
  result.x.resize(p.p.rows);
  double empty = 0.;
  int status =
      hpx_solve(handle.get(), result.x.empty() ? &empty : result.x.data(),
                &result.iterations);
  result.status = status == 0   ? "Solved"
                  : status == 1 ? "AlmostSolved"
                                : "CoreFailed";
  // The original legacy ABI exposes x/status/iterations only.
  result.objective = result.dual_objective = result.primal_residual =
      result.dual_residual = std::numeric_limits<double>::quiet_NaN();
  return result;
}
} // namespace umr
