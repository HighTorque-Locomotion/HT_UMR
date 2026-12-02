#include "umr/mesh_binding.hpp"
#include "umr/int_set.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
extern "C" float cblas_sdot64_(int64_t, const float *, int64_t, const float *,
                               int64_t);
namespace umr {
namespace {
Vec3 subtract(const Vec3 &a, const Vec3 &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
std::vector<double> batch_dot(const std::vector<Vec3> &a,
                              const std::vector<Vec3> &b) {
  std::vector<double> products(a.size() * 3);
  for (size_t i = 0; i < a.size(); ++i)
    for (int j = 0; j < 3; ++j)
      products[i * 3 + j] = a[i][j] * b[i][j];
  double ones[3] = {1., 1., 1.};
  return matmul({products.data(), a.size(), 3, 3, 1}, {ones, 3, 1, 1, 1});
}
float fdot(const Float3 &a, const Float3 &b) {
  return 0.f + cblas_sdot64_(3, a.data(), 1, b.data(), 1);
}
Float3 barycentric(const Vec3 &p, const std::array<Float3, 3> &t) {
  Float3 v0, v1;
  Vec3 v2, d0, d1;
  for (int j = 0; j < 3; ++j) {
    v0[j] = t[1][j] - t[0][j];
    v1[j] = t[2][j] - t[0][j];
    v2[j] = p[j] - static_cast<double>(t[0][j]);
    d0[j] = v0[j];
    d1[j] = v1[j];
  }
  double d00 = fdot(v0, v0), d01 = fdot(v0, v1), d11 = fdot(v1, v1),
         d20 = dot(v2.data(), 1, d0.data(), 1, 3),
         d21 = dot(v2.data(), 1, d1.data(), 1, 3),
         denom = d00 * d11 - d01 * d01;
  if (std::abs(denom) < 1e-12)
    return {1.f, 0.f, 0.f};
  double vv = (d11 * d20 - d01 * d21) / denom,
         ww = (d00 * d21 - d01 * d20) / denom, uu = (1. - vv) - ww;
  Float3 out = {static_cast<float>(uu), static_cast<float>(vv),
                static_cast<float>(ww)};
  for (auto &x : out)
    x = std::min(std::max(x, 0.f), 1.f);
  float sum = (out[0] + out[1]) + out[2];
  float divisor = static_cast<float>(std::max(static_cast<double>(sum), 1e-12));
  for (auto &x : out)
    x /= divisor;
  return out;
}
} // namespace
// Port of trimesh 5.2.2 triangles.closest_point; retains batch BLAS reductions.
std::vector<Vec3>
closest_triangle_points(const std::vector<std::array<Vec3, 3>> &t,
                        const std::vector<Vec3> &p) {
  if (t.size() != p.size())
    throw std::invalid_argument("need same number of triangles and points!");
  size_t n = t.size();
  std::vector<Vec3> ab(n), ac(n), ap(n), bp(n), cp(n), result(n);
  for (size_t i = 0; i < n; ++i) {
    ab[i] = subtract(t[i][1], t[i][0]);
    ac[i] = subtract(t[i][2], t[i][0]);
    ap[i] = subtract(p[i], t[i][0]);
    bp[i] = subtract(p[i], t[i][1]);
    cp[i] = subtract(p[i], t[i][2]);
  }
  auto d1 = batch_dot(ab, ap), d2 = batch_dot(ac, ap), d3 = batch_dot(ab, bp),
       d4 = batch_dot(ac, bp), d5 = batch_dot(ab, cp), d6 = batch_dot(ac, cp);
  constexpr double tol = 1e-13;
  for (size_t i = 0; i < n; ++i) {
    auto &a = t[i][0];
    auto &b = t[i][1];
    auto &c = t[i][2];
    if (ab[i][0] == 0 && ab[i][1] == 0 && ab[i][2] == 0) {
      double length =
          (ac[i][0] * ac[i][0] + ac[i][1] * ac[i][1]) + ac[i][2] * ac[i][2];
      double factor = length > 0
                          ? ((ap[i][0] * ac[i][0] + ap[i][1] * ac[i][1]) +
                             ap[i][2] * ac[i][2]) /
                                length
                          : 0.;
      factor = std::min(std::max(factor, 0.), 1.);
      for (int k = 0; k < 3; ++k)
        result[i][k] = a[k] + factor * ac[i][k];
      continue;
    }
    if (d1[i] < tol && d2[i] < tol) {
      result[i] = a;
      continue;
    }
    if (d3[i] > -tol && d4[i] <= d3[i]) {
      result[i] = b;
      continue;
    }
    double vc = d1[i] * d4[i] - d3[i] * d2[i];
    if (vc < tol && d1[i] > -tol && d3[i] < tol) {
      double v = d1[i] / (d1[i] - d3[i]);
      for (int k = 0; k < 3; ++k)
        result[i][k] = a[k] + v * ab[i][k];
      continue;
    }
    if (d6[i] > -tol && d5[i] <= d6[i]) {
      result[i] = c;
      continue;
    }
    double vb = d5[i] * d2[i] - d1[i] * d6[i];
    if (vb < tol && d2[i] > -tol && d6[i] < tol) {
      double w = d2[i] / (d2[i] - d6[i]);
      for (int k = 0; k < 3; ++k)
        result[i][k] = a[k] + w * ac[i][k];
      continue;
    }
    double va = d3[i] * d6[i] - d5[i] * d4[i];
    if (va < tol && d4[i] - d3[i] > -tol && d5[i] - d6[i] > -tol) {
      double d43 = d4[i] - d3[i], w = d43 / (d43 + (d5[i] - d6[i]));
      for (int k = 0; k < 3; ++k)
        result[i][k] = b[k] + w * (c[k] - b[k]);
      continue;
    }
    double denom = 1. / ((va + vb) + vc), v = vb * denom, w = vc * denom;
    for (int k = 0; k < 3; ++k)
      result[i][k] = (a[k] + ab[i][k] * v) + ac[i][k] * w;
  }
  return result;
}
MeshBinding bind_points_to_mesh(const std::vector<Float3> &points,
                                const std::vector<Float3> &vertices,
                                const std::vector<Face> &faces, int nearest_k) {
  std::vector<Vec3> v(vertices.size()), p(points.size());
  for (size_t i = 0; i < v.size(); ++i)
    for (int k = 0; k < 3; ++k)
      v[i][k] = vertices[i][k];
  for (size_t i = 0; i < p.size(); ++i)
    for (int k = 0; k < 3; ++k)
      p[i][k] = points[i][k];
  std::vector<std::vector<int>> vertex_faces(v.size());
  for (size_t i = 0; i < faces.size(); ++i)
    for (int id : faces[i])
      vertex_faces.at(id).push_back(i);
  KDTree tree(v);
  int k = std::min<int>(nearest_k, v.size());
  if (k <= 0)
    throw std::invalid_argument("nearest vertex count must be positive");
  auto nearest = tree.query(p, k);
  MeshBinding out;
  for (size_t i = 0; i < p.size(); ++i) {
    FaceSet candidate;
    for (int j = 0; j < k; ++j)
      for (int face : vertex_faces.at(nearest[i * k + j]))
        candidate.add(face);
    if (candidate.empty())
      candidate.add(0);
    auto ids = candidate.values();
    std::vector<std::array<Vec3, 3>> triangles;
    for (int id : ids) {
      auto face = faces.at(id);
      triangles.push_back({v.at(face[0]), v.at(face[1]), v.at(face[2])});
    }
    auto closest =
        closest_triangle_points(triangles, std::vector<Vec3>(ids.size(), p[i]));
    std::vector<double> distances;
    for (auto &point : closest) {
      auto delta = subtract(point, p[i]);
      distances.push_back((delta[0] * delta[0] + delta[1] * delta[1]) +
                          delta[2] * delta[2]);
    }
    size_t best = 0;
    for (size_t j = 1; j < ids.size(); ++j)
      if (distances[j] < distances[best] ||
          (!std::isnan(distances[best]) && std::isnan(distances[j])))
        best = j;
    int face_id = ids[best];
    auto face = faces[face_id];
    std::array<Float3, 3> triangle = {vertices[face[0]], vertices[face[1]],
                                      vertices[face[2]]};
    out.face_ids.push_back(face_id);
    out.bary.push_back(barycentric(closest[best], triangle));
    Float3 point, normal, a, b;
    for (int j = 0; j < 3; ++j) {
      point[j] = closest[best][j];
      a[j] = triangle[1][j] - triangle[0][j];
      b[j] = triangle[2][j] - triangle[0][j];
    }
    normal = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
              a[0] * b[1] - a[1] * b[0]};
    float divisor = static_cast<float>(
        std::max(static_cast<double>(std::sqrt(fdot(normal, normal))), 1e-12));
    for (auto &x : normal)
      x /= divisor;
    out.points.push_back(point);
    out.normals.push_back(normal);
    out.errors.push_back(static_cast<float>(std::sqrt(distances[best])));
  }
  return out;
}
} // namespace umr
