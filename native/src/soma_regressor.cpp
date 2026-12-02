// SOMA-X SkeletonTransfer._precompute_regressors and linear RBF operation
// order.
#include "umr/soma_regressor.hpp"
#include <ATen/TensorIndexing.h>
namespace umr {
using at::indexing::Slice;
namespace {
at::Tensor linear_basis(at::Tensor points, at::Tensor query) {
  auto n = points.size(0), d = points.size(1);
  auto options = points.options();
  auto diff = points.unsqueeze(1) - points.unsqueeze(0);
  auto k = at::sqrt((diff * diff).sum(-1));
  k = k +
      at::eye(n, options) * (points.scalar_type() == at::kHalf ? 1e-4 : 1e-8);
  auto p = at::cat({at::ones({n, 1}, options), points}, 1);
  auto z = at::zeros({d + 1, d + 1}, options);
  auto a = at::cat({at::cat({k, p}, 1), at::cat({p.transpose(0, 1), z}, 1)}, 0);
  auto [lu, piv] = at::linalg_lu_factor(a);
  auto dist = at::norm(points - query.unsqueeze(0), 2, {1}, false);
  auto rhs = at::cat({dist, at::ones({1}, options), query}, 0);
  return at::linalg_lu_solve(lu, piv, rhs.unsqueeze(1))
      .squeeze(1)
      .slice(0, 0, n);
}
} // namespace
SomaJointRegressor::SomaJointRegressor(at::Tensor parents, at::Tensor bind,
                                       at::Tensor vertices, at::Tensor weights,
                                       at::Tensor exclude) {
  auto device = vertices.device();
  auto ints = vertices.options().dtype(at::kLong);
  parents = parents.to(device, at::kLong);
  auto mask = (weights > 0) & (weights.index_select(1, parents) > 0);
  auto zero = at::nonzero(mask.sum(0) == 0).select(1, 0);
  auto current = parents.clone();
  mask.index_put_({Slice(), zero}, weights.index({Slice(), zero}) > 0);
  while (zero.numel() > 1) {
    auto selected =
        mask.index({Slice(), zero}) |
        (weights.index_select(1, current).index({Slice(), zero}) > 0);
    mask.index_put_({Slice(), zero}, selected);
    zero = at::nonzero(mask.sum(0) == 0).select(1, 0);
    auto update = parents.index_select(0, current);
    if (at::equal(update, current))
      break;
    current = update;
  }
  auto two = at::arange(2, ints);
  if (at::equal(zero, two)) {
    auto children = at::nonzero(parents == 1).select(1, 0);
    mask.select(1, 1).copy_(mask.index_select(1, children).any(1));
  }
  if (exclude.defined())
    mask.index_put_({exclude.to(device, at::kLong)}, false);
  mask_ = mask;
  auto source =
      vertices.scalar_type() == at::kHalf ? vertices.to(at::kFloat) : vertices;
  std::vector<at::Tensor> all, columns;
  std::vector<int64_t> crow{0};
  for (int64_t j = 0; j < bind.size(0); ++j) {
    if (!j) {
      crow.push_back(crow.back());
      continue;
    }
    auto ids = at::nonzero(mask.select(1, j)).select(1, 0);
    auto controls = source.index_select(0, ids);
    auto query = bind.index({j, Slice(0, 3), 3}).to(source.scalar_type());
    auto basis = linear_basis(controls, query);
    all.push_back(basis);
    columns.push_back(ids);
    crow.push_back(crow.back() + basis.numel());
  }
  auto rows = at::from_blob(crow.data(), {int64_t(crow.size())}, at::kLong)
                  .clone()
                  .to(device);
  matrix_ = at::sparse_csr_tensor(rows, at::cat(columns),
                                  at::cat(all).to(vertices.scalar_type()),
                                  {bind.size(0), vertices.size(0)},
                                  vertices.options().layout(at::kSparseCsr));
}
at::Tensor SomaJointRegressor::forward(at::Tensor vertices) const {
  bool single = vertices.dim() == 2;
  if (single)
    vertices = vertices.unsqueeze(0);
  auto b = vertices.size(0);
  auto flat = vertices.permute({1, 0, 2}).reshape({vertices.size(1), -1});
  auto out =
      at::mm(matrix_, flat).reshape({matrix_.size(0), b, 3}).permute({1, 0, 2});
  return single ? out[0] : out;
}
} // namespace umr
