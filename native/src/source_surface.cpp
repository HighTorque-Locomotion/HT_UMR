#include "umr/source_surface.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <stdexcept>
namespace umr {
namespace {
Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
Vec3 normalized(Vec3 v) {
  double n = std::max(row_norm3(v.data()), 1e-12);
  for (auto &x : v)
    x /= n;
  return v;
}
std::array<double, 9> basis(const std::vector<Float3> &v, const Face &f) {
  Vec3 a, b;
  for (int k = 0; k < 3; ++k) {
    a[k] = double(v.at(f[1])[k]) - double(v.at(f[0])[k]);
    b[k] = double(v.at(f[2])[k]) - double(v.at(f[0])[k]);
  }
  auto e1 = normalized(a), n = normalized(cross(a, b)),
       e2 = normalized(cross(n, e1));
  std::array<double, 9> out;
  for (int k = 0; k < 3; ++k) {
    out[k * 3] = e1[k];
    out[k * 3 + 1] = e2[k];
    out[k * 3 + 2] = n[k];
  }
  return out;
}
} // namespace
SourceSurface source_surface(const std::vector<Float3> &v,
                             const std::vector<Face> &faces,
                             const MeshBinding &binding) {
  if (binding.bary.size() != binding.face_ids.size())
    throw std::invalid_argument("binding barycentric size mismatch");
  SourceSurface out;
  out.points.resize(binding.face_ids.size());
  out.normals.resize(binding.face_ids.size());
  for (size_t s = 0; s < out.points.size(); ++s) {
    const auto &f = faces.at(binding.face_ids[s]);
    const auto &b = binding.bary[s];
    Float3 a, c, n;
    for (int k = 0; k < 3; ++k) {
      out.points[s][k] =
          (b[0] * v.at(f[0])[k] + b[1] * v.at(f[1])[k]) + b[2] * v.at(f[2])[k];
      a[k] = v.at(f[1])[k] - v.at(f[0])[k];
      c[k] = v.at(f[2])[k] - v.at(f[0])[k];
    }
    n = {a[1] * c[2] - a[2] * c[1], a[2] * c[0] - a[0] * c[2],
         a[0] * c[1] - a[1] * c[0]};
    Vec3 nd{n[0], n[1], n[2]};
    nd = normalized(nd);
    for (int k = 0; k < 3; ++k)
      out.normals[s][k] = float(nd[k]);
  }
  return out;
}
std::vector<Float3> source_normal_targets(const std::vector<Float3> &v,
                                          const std::vector<Float3> &ref,
                                          const std::vector<Face> &faces,
                                          const std::vector<int> &ids,
                                          const std::vector<Float3> &normals) {
  if (ids.size() != normals.size())
    throw std::invalid_argument("normal slot count mismatch");
  std::vector<Float3> out(ids.size());
  for (size_t s = 0; s < ids.size(); ++s) {
    auto a = basis(v, faces.at(ids[s])), b = basis(ref, faces.at(ids[s]));
    auto rotation = matmul({a.data(), 3, 3, 3, 1}, {b.data(), 3, 3, 1, 3});
    Vec3 n{normals[s][0], normals[s][1], normals[s][2]};
    n = normalized(n);
    Vec3 target;
    for (int row = 0; row < 3; ++row) {
      double sum = 0.;
      for (int k = 0; k < 3; ++k)
        sum += rotation[row * 3 + k] * n[k];
      target[row] = sum;
    }
    target = normalized(target);
    for (int k = 0; k < 3; ++k)
      out[s][k] = float(target[k]);
  }
  return out;
}
std::vector<std::array<float, 9>> source_face_rotations(
    const std::vector<Float3> &v, const std::vector<Float3> &ref,
    const std::vector<Face> &faces, const std::vector<int> &ids) {
  std::vector<std::array<float, 9>> out(ids.size());
  for (size_t s = 0; s < ids.size(); ++s) {
    auto a = basis(v, faces.at(ids[s])), b = basis(ref, faces.at(ids[s]));
    auto r = matmul({a.data(), 3, 3, 3, 1}, {b.data(), 3, 3, 1, 3});
    for (int k = 0; k < 9; ++k)
      out[s][k] = float(r[k]);
  }
  return out;
}
} // namespace umr
extern "C" {
void cblas_sgemm64_(int, int, int, int64_t, int64_t, int64_t, float,
                    const float *, int64_t, const float *, int64_t, float,
                    float *, int64_t);
void cblas_sgemv64_(int, int, int64_t, int64_t, float, const float *, int64_t,
                    const float *, int64_t, float, float *, int64_t);
}
namespace umr {
std::vector<Float3> source_to_retarget_frame(const std::vector<Float3> &points,
                                             const std::string &type,
                                             const std::string &up,
                                             size_t width) {
  std::string t = type, u = up;
  for (auto &c : t)
    c = std::tolower(static_cast<unsigned char>(c));
  for (auto &c : u)
    c = std::tolower(static_cast<unsigned char>(c));
  if (t != "soma" && u != "y")
    return points;
  std::array<float, 9> matrix =
      t == "soma" ? std::array<float, 9>{0, 0, 1, 1, 0, 0, 0, 1, 0}
                  : std::array<float, 9>{1, 0, 0, 0, 0, -1, 0, 1, 0};
  if (!width || points.size() % width)
    throw std::invalid_argument("invalid source frame width");
  std::vector<Float3> out(points.size());
  for (size_t i = 0; i < points.size(); i += width) {
    if (width == 1)
      cblas_sgemv64_(101, 111, 3, 3, 1.f, matrix.data(), 3, points[i].data(), 1,
                     0.f, out[i].data(), 1);
    else
      cblas_sgemm64_(101, 111, 112, width, 3, 3, 1.f, points[i].data(), 3,
                     matrix.data(), 3, 0.f, out[i].data(), 3);
  }
  return out;
}
CenteredSource center_source_template(const std::vector<Float3> &vertices,
                                      const std::vector<Float3> &joints,
                                      const std::string &mode, int pelvis,
                                      int spine) {
  CenteredSource out{vertices, joints, {0, 0, 0}};
  if (mode == "pelvis" || mode == "hips")
    out.center = joints.at(pelvis);
  else if (mode == "spine1")
    out.center = joints.at(spine);
  else if (mode.starts_with("bbox_ratio_")) {
    double ratio = std::stod(mode.substr(mode.rfind('_') + 1));
    if (vertices.empty())
      throw std::invalid_argument("zero-size array to reduction minimum");
    Float3 low = vertices[0], high = low;
    for (auto &v : vertices)
      for (int k = 0; k < 3; ++k) {
        low[k] = std::min(low[k], v[k]);
        high[k] = std::max(high[k], v[k]);
      }
    for (int k = 0; k < 3; ++k)
      out.center[k] = .5f * (low[k] + high[k]);
    out.center[1] = float(double(low[1]) + ratio * double(high[1] - low[1]));
  }
  for (auto *points : {&out.vertices, &out.joints})
    for (auto &point : *points)
      for (int k = 0; k < 3; ++k)
        point[k] -= out.center[k];
  return out;
}
} // namespace umr
