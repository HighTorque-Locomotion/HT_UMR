#include "umr/solver.hpp"
#include <algorithm>
extern "C" {
struct CscView {
  size_t rows, cols, nnz;
  const size_t *colptr;
  const size_t *rowval;
  const double *values;
};
struct ConeView {
  uint32_t kind;
  size_t dim;
  double parameter;
};
struct SolutionView {
  size_t n, m;
  const double *x;
  const double *s;
  const double *z;
  const char *status;
  uint32_t iterations;
  double objective, dual_objective, primal_residual, dual_residual;
};
uint32_t umr_solver_abi_version();
int umr_solver_create(const CscView *, const double *, const CscView *,
                      const double *, const ConeView *, size_t, const uint8_t *,
                      size_t, void **, char *, size_t);
int umr_solver_solve(void *, SolutionView *, char *, size_t);
void umr_solver_destroy(void *);
}
namespace umr {
namespace {
CscView view(const CscMatrix &a) {
  if (a.colptr.size() != a.cols + 1 || a.rowval.size() != a.values.size() ||
      a.colptr.empty() || a.colptr.front() != 0 ||
      a.colptr.back() != a.values.size() ||
      !std::is_sorted(a.colptr.begin(), a.colptr.end()))
    throw Error("ValueError", "Invalid native CSC buffers");
  if (std::any_of(a.rowval.begin(), a.rowval.end(),
                  [&](size_t r) { return r >= a.rows; }))
    throw Error("ValueError", "CSC row index out of bounds");
  return {a.rows,          a.cols,          a.values.size(),
          a.colptr.data(), a.rowval.data(), a.values.data()};
}
} // namespace
Solver::Solver(const CscMatrix &p, const std::vector<double> &q,
               const CscMatrix &a, const std::vector<double> &b,
               const std::vector<Cone> &cones, const Value &settings) {
  if (umr_solver_abi_version() != 1)
    throw Error("RuntimeError", "Unexpected native solver ABI");
  if (q.size() != p.cols || b.size() != a.rows)
    throw Error("ValueError", "Invalid QP vector sizes");
  auto pv = view(p), av = view(a);
  std::vector<ConeView> cv;
  for (auto &c : cones)
    cv.push_back({c.kind, c.dimension, c.parameter});
  auto json = settings.json();
  char error[2048]{};
  if (umr_solver_create(&pv, q.data(), &av, b.data(), cv.data(), cv.size(),
                        reinterpret_cast<const uint8_t *>(json.data()),
                        json.size(), &handle_, error, sizeof(error)))
    throw Error("ValueError", error);
}
Solver::~Solver() { umr_solver_destroy(handle_); }
SolverResult Solver::solve() {
  SolutionView v{};
  char error[2048]{};
  if (umr_solver_solve(handle_, &v, error, sizeof(error)))
    throw Error("RuntimeError", error);
  return {{v.x, v.x + v.n}, {v.s, v.s + v.m},  {v.z, v.z + v.m},
          v.status,         v.iterations,      v.objective,
          v.dual_objective, v.primal_residual, v.dual_residual};
}
} // namespace umr
