#include "umr/grail_motion.hpp"
#include "umr/scipy_rotation.hpp"
#include "umr/smplx.hpp"
#include "umr/value.hpp"
#include <charconv>
#include <cmath>
#include <fstream>
namespace umr {
namespace {
at::Tensor numeric(const Pickle &p) {
  if (!p)
    throw Error("KeyError", "Missing GRAIL object array");
  if (p->array)
    return array_tensor(*p->array).to(at::kDouble);
  if (p->kind == PickleValue::Kind::Float)
    return at::scalar_tensor(p->real, at::kDouble);
  if (p->kind == PickleValue::Kind::Integer)
    return at::scalar_tensor(double(p->integer), at::kDouble);
  if (p->kind == PickleValue::Kind::List ||
      p->kind == PickleValue::Kind::Tuple) {
    std::vector<at::Tensor> items;
    for (auto &v : p->items)
      items.push_back(numeric(v));
    if (items.empty())
      return at::empty({0}, at::kDouble);
    return at::stack(items);
  }
  throw Error("ValueError", "Invalid GRAIL numeric value");
}
std::string repr(double x) {
  if (std::isnan(x))
    return "nan";
  if (std::isinf(x))
    return x < 0 ? "-inf" : "inf";
  if (x == 0)
    return std::signbit(x) ? "-0.0" : "0.0";
  bool negative = std::signbit(x);
  if (negative)
    x = -x;
  char buffer[64];
  auto result = std::to_chars(buffer, buffer + sizeof buffer, x,
                              std::chars_format::scientific);
  std::string text(buffer, result.ptr);
  auto split = text.find('e');
  auto coefficient = text.substr(0, split);
  int exponent = std::stoi(text.substr(split + 1));
  std::string digits;
  for (auto c : coefficient)
    if (c != '.')
      digits += c;
  std::string out;
  if (exponent >= -4 && exponent < 16) {
    int point = exponent + 1;
    if (point <= 0)
      out = "0." + std::string(-point, '0') + digits;
    else if (size_t(point) >= digits.size())
      out = digits + std::string(point - digits.size(), '0') + ".0";
    else
      out = digits.substr(0, point) + "." + digits.substr(point);
  } else {
    out = coefficient + "e" + (exponent < 0 ? "-" : "+");
    auto exp = std::to_string(std::abs(exponent));
    if (exp.size() < 2)
      out += "0";
    out += exp;
  }
  return negative ? "-" + out : out;
}
} // namespace
std::array<double, 3> grail_object_scale(const Pickle &object) {
  auto value = object ? object->find("obj_scale") : Pickle{};
  if (!value)
    return {1., 1., 1.};
  auto tensor = numeric(value).reshape({-1});
  if (tensor.numel() == 1) {
    auto v = tensor.item<double>();
    return {v, v, v};
  }
  if (tensor.numel() < 3)
    throw Error("ValueError", "GRAIL object scale requires three coordinates");
  auto t = tensor.contiguous();
  auto p = t.data_ptr<double>();
  return {p[0], p[1], p[2]};
}
size_t write_grail_object_motion(const std::filesystem::path &file,
                                 const Pickle &object) {
  auto positions = numeric(object ? object->find("obj_t") : Pickle{})
                       .reshape({-1, 3})
                       .contiguous();
  auto rotations = numeric(object ? object->find("obj_R") : Pickle{})
                       .reshape({-1, 3, 3})
                       .contiguous();
  std::vector<std::array<double, 4>> quaternions;
  for (int64_t i = 0; i < rotations.size(0); ++i)
    quaternions.push_back(
        scipy_matrix_quaternion_wxyz(rotations.data_ptr<double>() + i * 9));
  std::ofstream out(file, std::ios::binary);
  out << "px,py,pz,qx,qy,qz,qw\r\n";
  for (int64_t i = 0; i < std::min(positions.size(0), rotations.size(0)); ++i) {
    auto p = positions.data_ptr<double>() + i * 3;
    auto q = quaternions[i];
    out << repr(p[0]) << "," << repr(p[1]) << "," << repr(p[2]) << ","
        << repr(q[1]) << "," << repr(q[2]) << "," << repr(q[3]) << ","
        << repr(q[0]) << "\r\n";
  }
  if (!out)
    throw Error("OSError", "Cannot save GRAIL object motion");
  return positions.size(0);
}
} // namespace umr
