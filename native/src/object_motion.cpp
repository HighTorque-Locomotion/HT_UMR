#include "umr/object_motion.hpp"
#include "umr/numerics.hpp"
#include "umr/source_cache.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
namespace umr {
namespace {
// CSV's newline/quote handling is retained, including CRLF and embedded lines.
std::vector<std::vector<std::string>> csv(std::istream &in) {
  std::vector<std::vector<std::string>> rows;
  std::vector<std::string> row;
  std::string field;
  bool quoted = false, started = false;
  char c;
  while (in.get(c)) {
    if (quoted) {
      if (c == '"') {
        if (in.peek() == '"') {
          in.get(c);
          field += c;
        } else
          quoted = false;
      } else
        field += c;
      continue;
    }
    if (c == '"' && field.empty()) {
      quoted = true;
      started = true;
    } else if (c == ',') {
      row.push_back(field);
      field.clear();
      started = true;
    } else if (c == '\n' || c == '\r') {
      if (c == '\r' && in.peek() == '\n')
        in.get(c);
      if (started || !field.empty() || !row.empty()) {
        row.push_back(field);
        rows.push_back(row);
      }
      field.clear();
      row.clear();
      started = false;
    } else {
      field += c;
      started = true;
    }
  }
  if (started || !field.empty() || !row.empty()) {
    row.push_back(field);
    rows.push_back(row);
  }
  return rows;
}
template <class T>
Array array(const std::vector<T> &v, const char *d, std::vector<size_t> s) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return make_array(d, s, false, std::move(b));
}
std::array<double, 9> rotation(std::array<double, 4> q) {
  double norm =
      std::sqrt(((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3]);
  if (norm == 0)
    throw Error("ValueError", "Found zero norm quaternions in `quat`.");
  for (auto &v : q)
    v /= norm;
  double x = q[0], y = q[1], z = q[2], w = q[3], x2 = x * x, y2 = y * y,
         z2 = z * z, w2 = w * w, xy = x * y, zw = z * w, xz = x * z, yw = y * w,
         yz = y * z, xw = x * w;
  return {x2 - y2 - z2 + w2, 2 * (xy - zw),      2 * (xz + yw),
          2 * (xy + zw),     -x2 + y2 - z2 + w2, 2 * (yz - xw),
          2 * (xz - yw),     2 * (yz + xw),      -x2 - y2 + z2 + w2};
}
} // namespace
Cache read_object_motion(const std::filesystem::path &path,
                         const std::vector<int32_t> &frames,
                         const ObjectMotionOptions &o) {
  std::ifstream in(path);
  if (!in)
    throw Error("FileNotFoundError", path.string());
  auto rows = csv(in);
  std::map<std::string, size_t> columns;
  if (!rows.empty())
    for (size_t i = 0; i < rows[0].size(); ++i)
      columns[rows[0][i]] = i;
  std::vector<std::string> keys = {"px", "py", "pz", "qx", "qy", "qz", "qw"};
  if (rows.size() < 2 || std::any_of(keys.begin(), keys.end(), [&](auto &k) {
        return !columns.contains(k);
      }))
    throw Error("ValueError", "Object trajectory CSV missing columns ['px', "
                              "'py', 'pz', 'qw', 'qx', 'qy', 'qz']: " +
                                  path.string());
  std::vector<std::array<float, 3>> positions;
  std::vector<std::array<double, 4>> quats;
  for (size_t i = 1; i < rows.size(); ++i) {
    std::array<double, 7> v;
    for (size_t j = 0; j < 7; ++j) {
      auto col = columns.at(keys[j]);
      if (col >= rows[i].size())
        throw Error("TypeError", "float() argument must be a string or a real "
                                 "number, not 'NoneType'");
      size_t consumed = 0;
      try {
        v[j] = std::stod(rows[i][col], &consumed);
      } catch (...) {
        throw Error("ValueError",
                    "could not convert string to float: " + rows[i][col]);
      }
      if (rows[i][col].find_first_not_of(" \t\r\n", consumed) !=
          std::string::npos)
        throw Error("ValueError",
                    "could not convert string to float: " + rows[i][col]);
    }
    positions.push_back({float(v[0]), float(v[1]), float(v[2])});
    quats.push_back({v[3], v[4], v[5], v[6]});
  }
  std::string up = o.output_up;
  for (char &c : up)
    c = std::tolower(static_cast<unsigned char>(c));
  bool y = o.convert_y_up && up == "y";
  std::array<double, 9> basis =
      y ? std::array<double, 9>{1, 0, 0, 0, 0, -1, 0, 1, 0}
        : std::array<double, 9>{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<float> outp, outr, outq;
  for (auto frame : frames) {
    auto id = std::clamp<int64_t>(frame, 0, positions.size() - 1);
    auto pos = positions[id];
    if (y) {
      std::swap(pos[1], pos[2]);
      pos[1] *= -1.f;
    }
    if (o.ground_align)
      pos[2] -= float(o.floor_y);
    pos[2] += float(o.ground_offset);
    for (auto v : pos)
      outp.push_back(v * float(o.scale));
    auto r = rotation(quats[id]);
    auto a = matmul({basis.data(), 3, 3, 3, 1}, {r.data(), 3, 3, 3, 1});
    auto b = matmul({a.data(), 3, 3, 3, 1}, {basis.data(), 3, 3, 1, 3});
    for (auto v : b)
      outr.push_back(float(v));
    auto q = matrix_quaternion_wxyz(b.data());
    float f[4];
    for (int i = 0; i < 4; ++i)
      f[i] = float(q[i]);
    float norm =
        std::sqrt(((f[0] * f[0] + f[1] * f[1]) + f[2] * f[2]) + f[3] * f[3]);
    norm = std::max(norm, 1e-12f);
    for (auto v : f)
      outq.push_back(v / norm);
  }
  return {{"positions", array(outp, "<f4", {frames.size(), 3})},
          {"rot_mats", array(outr, "<f4", {frames.size(), 3, 3})},
          {"quats_wxyz", array(outq, "<f4", {frames.size(), 4})},
          {"num_rows",
           array(std::vector<int64_t>{int64_t(positions.size())}, "<i8", {})}};
}
} // namespace umr
