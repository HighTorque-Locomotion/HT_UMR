// SOMA-X XYZW and procedural bind-alignment operations (NVIDIA, Apache-2.0).
#include "umr/soma_quaternion.hpp"
#include <ATen/TensorIndexing.h>
namespace umr {
using at::indexing::Ellipsis;
using at::indexing::Slice;
at::Tensor soma_quaternion_normalize(at::Tensor q) {
  TORCH_CHECK(q.size(-1) == 4, "Expected XYZW quaternion");
  return q / at::norm(q, 2, {-1}, true).clamp_min(1e-12);
}
at::Tensor soma_quaternion_conjugate(at::Tensor q) {
  auto out = q.clone();
  out.slice(-1, 0, 3).copy_(-out.slice(-1, 0, 3));
  return out;
}
at::Tensor soma_quaternion_multiply(at::Tensor a, at::Tensor b) {
  TORCH_CHECK(a.dim() > 0 && b.dim() > 0 && a.size(-1) == 4 && b.size(-1) == 4,
              "Expected XYZW operands");
  auto av = a.unbind(-1), bv = b.unbind(-1);
  auto ax = av[0], ay = av[1], az = av[2], aw = av[3], bx = bv[0], by = bv[1],
       bz = bv[2], bw = bv[3];
  return at::stack({aw * bx + ax * bw + ay * bz - az * by,
                    aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw,
                    aw * bw - ax * bx - ay * by - az * bz},
                   -1);
}
namespace {
at::Tensor standard(at::Tensor q) {
  q = soma_quaternion_normalize(q);
  return at::where(q.slice(-1, 3) < 0, -q, q);
}
at::Tensor norm_vec(at::Tensor v) {
  return v / at::linalg_vector_norm(v, 2, {-1}, true).clamp_min(1e-12);
}
at::Tensor project(at::Tensor v, at::Tensor axis) {
  return norm_vec(v - (v * axis).sum(-1, true) * axis);
}
} // namespace
at::Tensor soma_matrix_quaternion(at::Tensor r) {
  TORCH_CHECK(r.size(-1) == 3 && r.size(-2) == 3, "Expected rotation matrix");
  auto m = [&](int i, int j) { return r.select(-2, i).select(-1, j); };
  auto m00 = m(0, 0), m01 = m(0, 1), m02 = m(0, 2), m10 = m(1, 0),
       m11 = m(1, 1), m12 = m(1, 2), m20 = m(2, 0), m21 = m(2, 1),
       m22 = m(2, 2);
  auto squares = at::stack({1. + m00 - m11 - m22, 1. - m00 + m11 - m22,
                            1. - m00 - m11 + m22, 1. + m00 + m11 + m22},
                           -1);
  auto parts = squares.unbind(-1);
  auto xx = parts[0], yy = parts[1], zz = parts[2], ww = parts[3];
  auto xy = m01 + m10, xz = m02 + m20, yz = m12 + m21, xw = m21 - m12,
       yw = m02 - m20, zw = m10 - m01;
  auto candidates = at::stack(
      {at::stack({xx, xy, xz, xw}, -1), at::stack({xy, yy, yz, yw}, -1),
       at::stack({xz, yz, zz, zw}, -1), at::stack({xw, yw, zw, ww}, -1)},
      -2);
  auto largest = squares.argmax(-1);
  auto shape = largest.sizes().vec();
  shape.push_back(1);
  shape.push_back(4);
  auto ids = largest.unsqueeze(-1).unsqueeze(-1).expand(shape);
  return standard(candidates.gather(-2, ids).squeeze(-2));
}
at::Tensor soma_quaternion_twist(at::Tensor q, at::Tensor axis) {
  q = standard(q);
  auto half = soma_quaternion_normalize(
      at::cat({q.slice(-1, 0, 3), q.slice(-1, 3) + 1.}, -1));
  axis = axis.to(q.device(), at::kLong);
  TORCH_CHECK(!((axis < 0) | (axis > 2)).any().item<bool>(),
              "Invalid twist axis");
  at::Tensor imag;
  if (!axis.dim())
    imag = half.select(-1, axis.item<int>());
  else {
    while (axis.dim() < half.dim() - 1)
      axis = axis.unsqueeze(0);
    auto shape = half.sizes().vec();
    shape.pop_back();
    imag = half.slice(-1, 0, 3)
               .gather(-1, axis.expand(shape).unsqueeze(-1))
               .squeeze(-1);
  }
  return 4. * at::atan2(imag, half.select(-1, 3));
}
at::Tensor soma_axis_rotation(at::Tensor angles, int axis, at::Tensor signs) {
  auto signed_angles = angles * signs.to(angles.options()).unsqueeze(0),
       c = at::cos(signed_angles), s = at::sin(signed_angles),
       z = at::zeros_like(signed_angles), o = at::ones_like(signed_angles);
  at::Tensor out;
  if (axis == 0)
    out = at::stack({o, z, z, z, c, -s, z, s, c}, -1);
  else if (axis == 1)
    out = at::stack({c, z, s, z, o, z, -s, z, c}, -1);
  else if (axis == 2)
    out = at::stack({c, -s, z, s, c, z, z, z, o}, -1);
  else
    TORCH_CHECK(false, "Invalid rotation axis");
  auto shape = angles.sizes().vec();
  shape.push_back(3);
  shape.push_back(3);
  return out.reshape(shape);
}
at::Tensor soma_rodrigues(at::Tensor vectors) {
  TORCH_CHECK(vectors.dim() == 2 && vectors.size(1) == 3,
              "Expected Nx3 rotation vectors");
  auto n = vectors.size(0);
  auto theta = at::norm(vectors, 2, {1}, true);
  auto xyz = vectors.split(1, 1);
  auto x = xyz[0], y = xyz[1], z = xyz[2],
       zero = at::zeros({n, 1}, vectors.options());
  auto k = at::cat({zero, -z, y, z, zero, -x, -y, x, zero}, 1).view({n, 3, 3});
  auto eye = at::eye(3, vectors.options()).unsqueeze(0);
  auto c1 = at::ones_like(theta), c2 = at::ones_like(theta) * .5;
  auto mask = theta > 1e-4;
  if (mask.any().item<bool>()) {
    auto t = theta.index({mask});
    c1.index_put_({mask}, at::sin(t) / t);
    c2.index_put_({mask}, (1 - at::cos(t)) / (t * t));
  }
  return eye + c1.unsqueeze(-1) * k + c2.unsqueeze(-1) * at::bmm(k, k);
}
at::Tensor soma_matrix_euler(at::Tensor r) {
  auto sy = -r.index({Ellipsis, 2, 0}).clamp(-1., 1.);
  return at::stack(
      {at::atan2(r.index({Ellipsis, 2, 1}), r.index({Ellipsis, 2, 2})),
       at::asin(sy),
       at::atan2(r.index({Ellipsis, 1, 0}), r.index({Ellipsis, 0, 0}))},
      -1);
}
at::Tensor soma_bind_alignment(at::Tensor bind, at::Tensor starts,
                               at::Tensor ends) {
  bind = bind.to(at::kFloat);
  auto start = bind.index({starts}), end = bind.index({ends});
  auto rotation = start.index({Ellipsis, Slice(0, 3), Slice(0, 3)});
  auto span = norm_vec(end.index({Ellipsis, Slice(0, 3), 3}) -
                       start.index({Ellipsis, Slice(0, 3), 3}));
  auto lx = at::tensor({1.f, 0.f, 0.f}, start.options()),
       ly = at::tensor({0.f, 1.f, 0.f}, start.options()),
       lz = at::tensor({0.f, 0.f, 1.f}, start.options());
  auto up = at::matmul(rotation, lx);
  auto sign = at::where((up * span).sum(-1, true) >= 0., 1., -1.);
  auto x = span * sign;
  auto yc = at::matmul(rotation, ly), zc = at::matmul(rotation, lz),
       wy = ly.reshape({1, 3}).expand_as(x),
       wz = lz.reshape({1, 3}).expand_as(x);
  auto y = project(yc, x),
       yn = at::linalg_vector_norm(yc - (yc * x).sum(-1, true) * x, 2, {-1},
                                   false),
       zp = project(zc, x),
       zn = at::linalg_vector_norm(zc - (zc * x).sum(-1, true) * x, 2, {-1},
                                   false),
       wyp = project(wy, x),
       wyn = at::linalg_vector_norm(wy - (wy * x).sum(-1, true) * x, 2, {-1},
                                    false),
       wzp = project(wz, x);
  y = at::where((yn > 1e-8).reshape({-1, 1}), y, zp);
  y = at::where(((yn > 1e-8) | (zn > 1e-8)).reshape({-1, 1}), y, wyp);
  y = at::where(((yn > 1e-8) | (zn > 1e-8) | (wyn > 1e-8)).reshape({-1, 1}), y,
                wzp);
  auto z = norm_vec(at::cross(x, y, -1));
  y = norm_vec(at::cross(z, x, -1));
  return soma_matrix_quaternion(at::stack({x, y, z}, -1));
}
} // namespace umr
