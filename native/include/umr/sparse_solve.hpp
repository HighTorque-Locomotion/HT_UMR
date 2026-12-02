#pragma once
#include <vector>
namespace umr {
struct SparseSystem {
  int size;
  std::vector<int> colptr, rows;
  std::vector<double> values;
};
// RHS and result are column-major, matching scipy.sparse.linalg.spsolve.
std::vector<double> sparse_solve(SparseSystem matrix, std::vector<double> rhs,
                                 int columns);
} // namespace umr
