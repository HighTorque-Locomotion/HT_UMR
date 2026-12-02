// Binary64 dispatch follows NumPy 1.26.4 matmul.c.src and arraytypes.c.src.
// Source: https://github.com/numpy/numpy/tree/v1.26.4/numpy/core/src
// NumPy BSD license is retained in native/reference/NumPy-LICENSE.txt.
#include "umr/numerics.hpp"
#include "umr/value.hpp"
#include <cmath>
#include <limits>
extern "C" {
void cblas_dgemm64_(int, int, int, int64_t, int64_t, int64_t, double,
                    const double *, int64_t, const double *, int64_t, double,
                    double *, int64_t);
void cblas_dgemv64_(int, int, int64_t, int64_t, double, const double *, int64_t,
                    const double *, int64_t, double, double *, int64_t);
void cblas_dsyrk64_(int, int, int, int64_t, int64_t, double, const double *,
                    int64_t, double, double *, int64_t);
double cblas_ddot64_(int64_t, const double *, int64_t, const double *, int64_t);
}
namespace umr {
namespace {
constexpr int Row = 101, Col = 102, NoTrans = 111, Trans = 112, Upper = 121;
bool blasable(ptrdiff_t outer, ptrdiff_t inner, size_t width) {
  return inner == 1 && outer >= 0 && static_cast<size_t>(outer) >= width &&
         outer < std::numeric_limits<int64_t>::max();
}
void gemv(MatrixView matrix, const double *vector, ptrdiff_t increment,
          double *out) {
  bool c = blasable(matrix.row_stride, matrix.col_stride, matrix.cols);
  cblas_dgemv64_(c ? Col : Row, Trans, matrix.cols, matrix.rows, 1.,
                 matrix.data, c ? matrix.row_stride : matrix.col_stride, vector,
                 increment, 0., out, 1);
}
} // namespace
MatrixView matrix_view(const Array &a) {
  if (a.dtype != "<f8" && a.dtype != "=f8")
    throw Error("ValueError",
                "Native numerical matrix requires native float64");
  if (a.shape.size() != 2)
    throw Error("ValueError", "Numerical matrix requires two dimensions");
  return {reinterpret_cast<const double *>(a.data), a.shape[0], a.shape[1],
          a.strides[0] / 8, a.strides[1] / 8};
}
double dot(const double *a, ptrdiff_t sa, const double *b, ptrdiff_t sb,
           size_t n) {
  double sum = 0.;
  if (sa > 0 && sb > 0 && n < size_t(std::numeric_limits<int64_t>::max())) {
    if (n)
      sum += cblas_ddot64_(n, a, sa, b, sb);
  } else {
    for (size_t i = 0; i < n; ++i)
      sum += a[ptrdiff_t(i) * sa] * b[ptrdiff_t(i) * sb];
  }
  return sum;
}
double norm3(const double *x) { return std::sqrt(dot(x, 1, x, 1, 3)); }
// NumPy 1.26.4 einsum_sumprod.c.src, contiguous row contraction with
// SSE2 baseline: two lanes accumulate x0^2+x2^2 and x1^2, then reduce.
// This deliberately differs from both row_norm3 and BLAS norm3.
double legacy_target_norm3(const double *x) {
  return std::sqrt((x[0] * x[0] + x[2] * x[2]) + x[1] * x[1]);
}
double row_norm3(const double *x) {
  double a = x[0] * x[0], b = x[1] * x[1], c = x[2] * x[2];
  return std::sqrt((a + b) + c);
}
std::vector<double> matmul(MatrixView a, MatrixView b) {
  if (a.cols != b.rows)
    throw Error("ValueError", "Matrix inner dimensions differ");
  size_t m = a.rows, n = a.cols, p = b.cols;
  if (p && m > std::numeric_limits<size_t>::max() / p)
    throw Error("ValueError", "Matrix output overflow");
  std::vector<double> out(m * p, 0.);
  bool ac = blasable(a.row_stride, a.col_stride, n),
       af = blasable(a.col_stride, a.row_stride, m),
       bc = blasable(b.row_stride, b.col_stride, p),
       bf = blasable(b.col_stride, b.row_stride, n);
  bool huge = m >= size_t(INT64_MAX) || n >= size_t(INT64_MAX) ||
              p >= size_t(INT64_MAX);
  auto scalar = [&]() {
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < p; ++j) {
        double v = 0.;
        for (size_t k = 0; k < n; ++k)
          v +=
              a.data[ptrdiff_t(i) * a.row_stride +
                     ptrdiff_t(k) * a.col_stride] *
              b.data[ptrdiff_t(k) * b.row_stride + ptrdiff_t(j) * b.col_stride];
        out[i * p + j] = v;
      }
  };
  if (huge || m == 0 || n == 0 || p == 0) {
    scalar();
    return out;
  }
  if (m == 1 || n == 1 || p == 1) {
    if (m == 1 && p == 1)
      out[0] = dot(a.data, a.col_stride, b.data, b.row_stride, n);
    else if (n == 1 && (p == 1 || m == 1))
      scalar();
    else if (m == 1 && (bc || bf) && blasable(a.col_stride, 1, 1))
      gemv(b.transpose(), a.data, a.col_stride, out.data());
    else if (p == 1 && (ac || af) && blasable(b.row_stride, 1, 1))
      gemv(a, b.data, b.row_stride, out.data());
    else
      scalar();
    return out;
  }
  if (!(ac || af) || !(bc || bf)) {
    scalar();
    return out;
  }
  int ta = ac ? NoTrans : Trans, tb = bc ? NoTrans : Trans;
  int64_t lda = ac ? a.row_stride : a.col_stride,
          ldb = bc ? b.row_stride : b.col_stride;
  if (a.data == b.data && m == p && a.row_stride == b.col_stride &&
      a.col_stride == b.row_stride && ta != tb) {
    cblas_dsyrk64_(Row, Upper, ta, p, n, 1., a.data, ta == NoTrans ? lda : ldb,
                   0., out.data(), p);
    for (size_t i = 0; i < p; ++i)
      for (size_t j = i + 1; j < p; ++j)
        out[j * p + i] = out[i * p + j];
  } else
    cblas_dgemm64_(Row, ta, tb, m, p, n, 1., a.data, lda, b.data, ldb, 0.,
                   out.data(), p);
  return out;
}
} // namespace umr
