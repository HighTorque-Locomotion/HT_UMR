#include "umr/scipy_rotation.hpp"
#include "umr/numerics.hpp"
#include "umr/source_cache.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" {
void dgetrf_64_(const int64_t *, const int64_t *, double *, const int64_t *,
                int64_t *, int64_t *);
void dgesdd_64_(const char *, const int64_t *, const int64_t *, double *,
                const int64_t *, double *, double *, const int64_t *, double *,
                const int64_t *, double *, const int64_t *, int64_t *,
                int64_t *);
}
namespace umr {
std::array<double, 4> scipy_matrix_quaternion_wxyz(const double *input) {
  double matrix[9], lu[9];
  std::copy(input, input + 9, matrix);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      lu[j * 3 + i] = input[i * 3 + j];
  int64_t three = 3, info = 0, pivot[3];
  dgetrf_64_(&three, &three, lu, &three, pivot, &info);
  int sign = info > 0 ? 0 : 1;
  for (int i = 0; i < 3; ++i) {
    if (pivot[i] != i + 1)
      sign = -sign;
    if (lu[i * 3 + i] < 0)
      sign = -sign;
  }
  if (sign <= 0)
    throw Error("ValueError", "Non-positive determinant in rotation matrix");
  auto gram = matmul({matrix, 3, 3, 3, 1}, {matrix, 3, 3, 1, 3});
  bool orthogonal = true;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double expected = i == j ? 1. : 0.;
      orthogonal = orthogonal && std::abs(gram[i * 3 + j] - expected) <=
                                     1e-12 + 1e-5 * std::abs(expected);
    }
  if (!orthogonal) {
    double a[9], u[9], vt[9], s[3], query;
    int64_t lwork = -1, iwork[24];
    char job = 'A';
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        a[j * 3 + i] = input[i * 3 + j];
    dgesdd_64_(&job, &three, &three, a, &three, s, u, &three, vt, &three,
               &query, &lwork, iwork, &info);
    if (info)
      throw Error("LinAlgError", "SVD did not converge");
    lwork = int64_t(query);
    std::vector<double> work(lwork);
    dgesdd_64_(&job, &three, &three, a, &three, s, u, &three, vt, &three,
               work.data(), &lwork, iwork, &info);
    if (info)
      throw Error("LinAlgError", "SVD did not converge");
    double ur[9], vtr[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        ur[i * 3 + j] = u[j * 3 + i];
        vtr[i * 3 + j] = vt[j * 3 + i];
      }
    auto product = matmul({ur, 3, 3, 3, 1}, {vtr, 3, 3, 3, 1});
    std::copy(product.begin(), product.end(), matrix);
  }
  return matrix_quaternion_wxyz(matrix);
}
} // namespace umr
