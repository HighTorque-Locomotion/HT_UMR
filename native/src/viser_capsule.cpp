// Native port of Trimesh 5.2.2 capsule/revolve/merge_vertices.
// MIT license: native/reference/Trimesh-LICENSE.md.
#include "umr/viser_capsule.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <map>
namespace umr {
namespace {
#include "umr/viser_capsule_angles.inc"
using Point = std::array<double, 3>;
using Face = std::array<uint32_t, 3>;
} // namespace
Cache make_viser_capsule(double height, double radius) {
  height = std::abs(height);
  radius = std::abs(radius);
  std::vector<Point> vertices;
  for (auto &a : longitude)
    for (int j = 0; j < 18; ++j) {
      double r = latitude[j][0] * radius, z = latitude[j][1] * radius;
      z += j < 9 ? -height / 2. : height / 2.;
      vertices.push_back({a[0] * r, a[1] * r, z});
    }
  std::vector<Face> one, faces;
  for (uint32_t j = 0; j < 17; ++j)
    for (auto f : {Face{j, j + 18, j + 1}, Face{j + 1, j + 18, j + 19}}) {
      Point a, b, c;
      for (int k = 0; k < 3; ++k) {
        a[k] = vertices[f[1]][k] - vertices[f[0]][k];
        b[k] = vertices[f[2]][k] - vertices[f[0]][k];
      }
      c = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
           a[0] * b[1] - a[1] * b[0]};
      double area = std::sqrt((c[0] * c[0] + c[1] * c[1]) + c[2] * c[2]) * .5;
      if (area > 1e-8)
        one.push_back(f);
    }
  for (uint32_t i = 0; i < 32; ++i)
    for (auto f : one) {
      for (auto &v : f)
        v = (v + i * 18) % vertices.size();
      faces.push_back(f);
    }
  {
    std::vector<bool> referenced(vertices.size(), faces.empty());
    for (auto &f : faces)
      for (auto v : f)
        referenced[v] = true;
    std::map<std::array<int64_t, 3>, uint32_t> unique;
    std::vector<uint32_t> inverse(vertices.size());
    std::vector<Point> merged;
    for (size_t i = 0; i < vertices.size(); ++i)
      if (referenced[i]) {
        std::array<int64_t, 3> key;
        for (int k = 0; k < 3; ++k) {
          double n = std::nearbyint(vertices[i][k] * 1e8);
          key[k] = (!std::isfinite(n) || n >= 0x1p63 || n < -0x1p63)
                       ? INT64_MIN
                       : static_cast<int64_t>(n);
        }
        auto [entry, inserted] = unique.emplace(key, merged.size());
        if (inserted)
          merged.push_back(vertices[i]);
        inverse[i] = entry->second;
      }
    vertices = std::move(merged);
    for (auto &f : faces)
      for (auto &v : f)
        v = inverse[v];
  }
  std::vector<std::byte> vb(vertices.size() * 3 * sizeof(float)),
      fb(faces.size() * 3 * sizeof(uint32_t));
  for (size_t i = 0; i < vertices.size(); ++i)
    for (int j = 0; j < 3; ++j) {
      float x = vertices[i][j];
      std::memcpy(vb.data() + (i * 3 + j) * sizeof(float), &x, sizeof(float));
    }
  if (!fb.empty())
    std::memcpy(fb.data(), faces.data(), fb.size());
  return {
      {"vertices",
       make_array("<f4", {vertices.size(), 3}, false, std::move(vb))},
      {"faces", make_array("<u4", {faces.size(), 3}, false, std::move(fb))}};
}
} // namespace umr
