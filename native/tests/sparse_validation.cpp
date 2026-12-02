#include "umr/sparse_solve.hpp"
#include <stdexcept>
int main() {
  std::vector<umr::SparseSystem> invalid = {{1, {}, {}, {}},
                                            {1, {0, 2}, {0}, {1.}},
                                            {2, {0, 1, 0}, {0}, {1.}},
                                            {1, {0, 1}, {1}, {1.}},
                                            {1, {1, 1}, {}, {}}};
  for (auto &matrix : invalid) {
    try {
      umr::sparse_solve(matrix, std::vector<double>(matrix.size, 1.), 1);
      return 1;
    } catch (const std::invalid_argument &) {
    }
  }
  return 0;
}
