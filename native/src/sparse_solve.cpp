#include "umr/sparse_solve.hpp"
extern "C" {
#include "slu_ddefs.h"
}
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_set>
namespace {
thread_local std::unordered_set<void *> allocations;
}
extern "C" void *umr_superlu_malloc(size_t size) {
  void *p = std::malloc(size);
  if (!p && size)
    throw std::bad_alloc();
  if (p)
    allocations.insert(p);
  return p;
}
extern "C" void umr_superlu_free(void *p) {
  allocations.erase(p);
  std::free(p);
}
extern "C" void umr_superlu_abort(char *message) {
  throw std::runtime_error(message);
}
namespace umr {
std::vector<double> sparse_solve(SparseSystem matrix, std::vector<double> rhs,
                                 int columns) {
  if (matrix.size < 0 || columns < 0 ||
      rhs.size() != static_cast<size_t>(matrix.size) * columns)
    throw std::invalid_argument("sparse rhs size mismatch");
  if (matrix.colptr.size() != static_cast<size_t>(matrix.size) + 1 ||
      matrix.rows.size() != matrix.values.size() ||
      matrix.values.size() >
          static_cast<size_t>(std::numeric_limits<int>::max()) ||
      matrix.colptr.front() != 0 ||
      matrix.colptr.back() != static_cast<int>(matrix.values.size()))
    throw std::invalid_argument("invalid sparse CSC buffer sizes or endpoints");
  for (size_t i = 1; i < matrix.colptr.size(); ++i)
    if (matrix.colptr[i] < matrix.colptr[i - 1] || matrix.colptr[i] < 0 ||
        static_cast<size_t>(matrix.colptr[i]) > matrix.values.size())
      throw std::invalid_argument("invalid sparse CSC column pointers");
  for (int row : matrix.rows)
    if (row < 0 || row >= matrix.size)
      throw std::invalid_argument("sparse CSC row index out of bounds");
  if (matrix.size == 0 || columns == 0)
    return rhs;
  struct Cleanup {
    ~Cleanup() {
      for (void *p : allocations)
        std::free(p);
      allocations.clear();
    }
  } cleanup;
  SuperMatrix a{}, b{}, l{}, u{};
  SuperLUStat_t stat;
  superlu_options_t options;
  set_default_options(&options);
  options.ColPerm = COLAMD;
  std::vector<int> perm_c(matrix.size), perm_r(matrix.size);
  int info = 0;
  dCreate_CompCol_Matrix(&a, matrix.size, matrix.size, matrix.values.size(),
                         matrix.values.data(), matrix.rows.data(),
                         matrix.colptr.data(), SLU_NC, SLU_D, SLU_GE);
  dCreate_Dense_Matrix(&b, matrix.size, columns, rhs.data(), matrix.size,
                       SLU_DN, SLU_D, SLU_GE);
  StatInit(&stat);
  dgssv(&options, &a, perm_c.data(), perm_r.data(), &l, &u, &b, &stat, &info);
  StatFree(&stat);
  Destroy_SuperMatrix_Store(&a);
  Destroy_SuperMatrix_Store(&b);
  if (l.Store)
    Destroy_SuperNode_Matrix(&l);
  if (u.Store)
    Destroy_CompCol_Matrix(&u);
  if (info != 0)
    throw std::runtime_error("SuperLU solve info=" + std::to_string(info));
  return rhs;
}
} // namespace umr
