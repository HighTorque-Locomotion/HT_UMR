// SOMA-X barycentric_interp area-normal tetrahedral transfer, native
// ATen/LAPACK.
#include "umr/soma_tetra.hpp"
#include "umr/proximity.hpp"
#include "umr/value.hpp"
#include <ATen/TensorIndexing.h>
extern "C" void dgesv_64_(const int64_t *, const int64_t *, double *,
                          const int64_t *, int64_t *, double *, const int64_t *,
                          int64_t *);
namespace umr {
using at::indexing::Slice;
SomaTetraTransfer::SomaTetraTransfer(at::Tensor vertices, at::Tensor faces,
                                     at::Tensor target) {
  auto device = vertices.device();
  auto v = vertices.to(at::kCPU).contiguous();
  auto f = faces.to(at::kCPU, at::kLong).contiguous();
  auto t = target.to(at::kCPU).contiguous();
  if (v.scalar_type() != at::kFloat || t.scalar_type() != at::kFloat ||
      v.dim() != 2 || t.dim() != 2 || f.dim() != 2 || v.size(1) != 3 ||
      t.size(1) != 3 || f.size(1) != 3)
    throw Error("ValueError", "SOMA tetra transfer requires float32 Nx3 "
                              "geometry and triangular faces");
  std::vector<Vec3> verts(v.size(0)), queries(t.size(0));
  std::vector<Face> triangles(f.size(0));
  for (size_t i = 0; i < verts.size(); ++i)
    for (int j = 0; j < 3; ++j)
      verts[i][j] = v.data_ptr<float>()[3 * i + j];
  for (size_t i = 0; i < queries.size(); ++i)
    for (int j = 0; j < 3; ++j)
      queries[i][j] = t.data_ptr<float>()[3 * i + j];
  for (size_t i = 0; i < triangles.size(); ++i)
    for (int j = 0; j < 3; ++j) {
      auto id = f.data_ptr<int64_t>()[3 * i + j];
      if (id < 0 || id >= v.size(0))
        throw Error("IndexError", "SOMA tetra source vertex out of bounds");
      triangles[i][j] = id;
    }
  auto projection = project_surface(verts, triangles, queries);
  auto ids =
      at::from_blob(projection.faces.data(), {t.size(0)}, at::kLong).clone();
  std::vector<Float3> p3(triangles.size());
  for (size_t i = 0; i < triangles.size(); ++i) {
    auto face = triangles[i];
    Float3 a, b;
    for (int j = 0; j < 3; ++j) {
      a[j] = v.data_ptr<float>()[3 * face[1] + j] -
             v.data_ptr<float>()[3 * face[0] + j];
      b[j] = v.data_ptr<float>()[3 * face[2] + j] -
             v.data_ptr<float>()[3 * face[0] + j];
    }
    Float3 n{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0]};
    for (int j = 0; j < 3; ++j)
      p3[i][j] = v.data_ptr<float>()[3 * face[0] + j] + n[j];
  }
  auto bary = at::empty({t.size(0), 4}, at::kFloat);
  for (int64_t i = 0; i < t.size(0); ++i) {
    auto id = projection.faces[i];
    auto face = triangles.at(id);
    double matrix[9], rhs[3];
    for (int j = 0; j < 3; ++j) {
      float origin = v.data_ptr<float>()[3 * face[0] + j];
      matrix[j] = v.data_ptr<float>()[3 * face[1] + j] - origin;
      matrix[3 + j] = v.data_ptr<float>()[3 * face[2] + j] - origin;
      matrix[6 + j] = p3[id][j] - origin;
      rhs[j] = t.data_ptr<float>()[3 * i + j] - origin;
    }
    int64_t n = 3, nrhs = 1, piv[3], info;
    dgesv_64_(&n, &nrhs, matrix, &n, piv, rhs, &n, &info);
    if (info)
      throw Error("LinAlgError", "Singular matrix");
    float b1 = rhs[0], b2 = rhs[1], b3 = rhs[2];
    auto dst = bary.data_ptr<float>() + 4 * i;
    dst[0] = 1.f - ((b1 + b2) + b3);
    dst[1] = b1;
    dst[2] = b2;
    dst[3] = b3;
  }
  faces_ = f.to(device);
  face_ids_ = ids.to(device);
  bary_ = bary.to(device);
  tet_faces_ =
      at::cat({f, at::arange(f.size(0), at::kLong).unsqueeze(1) + v.size(0)}, 1)
          .to(device);
}
at::Tensor SomaTetraTransfer::forward(at::Tensor v) const {
  bool single = v.dim() == 2;
  if (single)
    v = v.unsqueeze(0);
  auto f = faces_.to(v.device());
  auto a = v.index_select(1, f.select(1, 0)),
       b = v.index_select(1, f.select(1, 1)),
       c = v.index_select(1, f.select(1, 2));
  auto p = a + at::cross(b - a, c - a, -1);
  auto vt = at::cat({v, p}, 1);
  auto tet =
      tet_faces_.to(v.device()).index_select(0, face_ids_.to(v.device()));
  auto bc = bary_.to(v.device(), v.scalar_type()).unsqueeze(0);
  auto out = vt.index_select(1, tet.select(1, 0)) * bc.slice(2, 0, 1) +
             vt.index_select(1, tet.select(1, 1)) * bc.slice(2, 1, 2) +
             vt.index_select(1, tet.select(1, 2)) * bc.slice(2, 2, 3) +
             vt.index_select(1, tet.select(1, 3)) * bc.slice(2, 3, 4);
  return single ? out[0] : out;
}
} // namespace umr
