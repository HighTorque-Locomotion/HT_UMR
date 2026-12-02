#pragma once
#include <array>
#include <string>
namespace umr::three {
namespace fdlibm { double sin(double); double cos(double); }
using Matrix = std::array<double, 16>;
using Vector = std::array<double, 3>;
using Quaternion = std::array<double, 4>;
inline Matrix identity() {
  return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}
Matrix multiply(const Matrix &, const Matrix &);
Matrix inverse(const Matrix &);
double determinant(const Matrix &);
Matrix rotation(const Vector &, const std::string &);
Matrix compose(const Vector &, const Quaternion &, const Vector &);
Quaternion quaternion(const Matrix &);
} // namespace umr::three
