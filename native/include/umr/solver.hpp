#pragma once
#include "umr/value.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
namespace umr {
struct CscMatrix {
  size_t rows, cols;
  std::vector<size_t> colptr, rowval;
  std::vector<double> values;
};
struct Cone {
  uint32_t kind;
  size_t dimension;
  double parameter = 0;
};
struct SolverResult {
  std::vector<double> x, s, z;
  std::string status;
  uint32_t iterations;
  double objective, dual_objective, primal_residual, dual_residual;
};
class Solver {
  void *handle_ = nullptr;

public:
  Solver(const CscMatrix &p, const std::vector<double> &q, const CscMatrix &a,
         const std::vector<double> &b, const std::vector<Cone> &cones,
         const Value &settings);
  ~Solver();
  Solver(const Solver &) = delete;
  Solver &operator=(const Solver &) = delete;
  SolverResult solve();
};
} // namespace umr
