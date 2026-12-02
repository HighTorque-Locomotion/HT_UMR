// Port of SOMA-X geometry/transforms.py (NVIDIA, Apache-2.0).
#include "umr/warp_alignment.hpp"
#include <ATen/TensorIndexing.h>
namespace umr {
using at::indexing::Slice;
namespace {
at::Tensor valid_rotations(at::Tensor r) {
  auto finite = at::isfinite(r).all(-1).all(-1), det = at::linalg_det(r);
  auto valid = at::isfinite(det) & (det > 0) & ((det - 1).abs() <= 1e-2);
  auto error = (at::matmul(r.transpose(-2, -1), r) - at::eye(3, r.options()))
                   .abs()
                   .amax({-2, -1});
  return finite & valid & at::isfinite(error) & (error <= 1e-2);
}
at::Tensor kabsch(at::Tensor h) {
  auto [u, s, vh] = at::linalg_svd(h);
  auto uv = at::matmul(u, vh.transpose(-2, -1));
  auto sign = at::where(at::linalg_det(uv) < 0, -1., 1.);
  auto correction = at::eye(3, h.options()).expand(h.sizes()).clone();
  correction.index_put_({-1, -1}, sign);
  return at::matmul(at::matmul(u, correction), vh);
}
at::Tensor reference_auto(at::Tensor a, at::Tensor b) {
  auto h = at::einsum("...ni,...nj->...ij", {a, b});
  if (a.size(-2) >= 2) {
    auto p0 = a[0], p1 = a[1], q0 = b[0], q1 = b[1];
    auto ns = at::cross(p0, p1, -1), nd = at::cross(q0, q1, -1);
    auto ls = at::linalg_vector_norm(ns, 2, {-1}, true),
         ld = at::linalg_vector_norm(nd, 2, {-1}, true);
    auto ss = at::linalg_vector_norm(p0, 2, {-1}, true) / (ls + 1e-8),
         sd = at::linalg_vector_norm(q0, 2, {-1}, true) / (ld + 1e-8);
    auto valid = (ls[0] > 1e-9) & (ld[0] > 1e-9);
    if (valid.any().item<bool>())
      h = h + at::where(valid.unsqueeze(-1).unsqueeze(-1).expand(h.sizes()),
                        at::einsum("...i,...j->...ij", {ns * ss, nd * sd}), 0.);
  }
  auto scale = h.abs().sum(-1).amax(-1).clamp_min(1e-8);
  auto volume = at::linalg_det(h).abs() / scale.pow(3);
  auto weight = ((1e-6 - volume) / 1e-6).clamp(0., 1.);
  h = h + (0.05 * weight * scale).unsqueeze(-1).unsqueeze(-1) *
              at::eye(3, h.options()).expand(h.sizes());
  auto row = h.abs().sum(-1);
  auto norm = std::get<0>(row.max(-1, true)).unsqueeze(-1);
  auto r = h / (norm + 1e-8);
  auto eye = at::eye(3, h.options()).expand(h.sizes());
  for (int i = 0; i < 30; ++i) {
    auto product = at::matmul(r.transpose(-2, -1), r);
    auto term = 3. * eye - product;
    r = at::matmul(r, term) * .5;
  }
  auto sign = at::where(at::linalg_det(r) < 0, -1., 1.);
  auto corrected = r.clone();
  corrected.index_put_({Slice(), 2},
                       r.index({Slice(), 2}) * sign.unsqueeze(-1));
  r = corrected;
  auto needs = (~valid_rotations(r)) | (at::linalg_det(h) < 0);
  if (!needs.any().item<bool>())
    return r;
  return at::where(needs.unsqueeze(-1).unsqueeze(-1), kabsch(h), r);
}
} // namespace
at::Tensor WarpAlignment::align(at::Tensor a, at::Tensor b, at::Tensor offsets,
                                at::Tensor counts) {
  auto [cov, r] = raw_align(a, b, offsets, counts);
  if (!r.numel())
    return r;
  auto valid = valid_rotations(r);
  if (valid.all().item<bool>())
    return r;
  auto fallback = r.clone(), bad = at::nonzero(~valid).flatten().cpu();
  for (int64_t i = 0; i < bad.numel(); ++i) {
    auto j = bad[i].item<int64_t>(), start = offsets[j].item<int64_t>(),
         end = start + counts[j].item<int64_t>();
    fallback[j].copy_(
        reference_auto(a.slice(0, start, end), b.slice(0, start, end)));
  }
  return at::where(valid.unsqueeze(-1).unsqueeze(-1), r, fallback);
}
} // namespace umr
