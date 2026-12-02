// Operation-order port of SOMA-X geometry/laplacian.py hard constraints.
#include "umr/soma_laplacian.hpp"
#include <ATen/TensorIndexing.h>
namespace umr {
using at::indexing::Slice;
SomaLaplacian::SomaLaplacian(at::Tensor v, at::Tensor f, at::Tensor anchors) {
  auto options = v.options().layout(at::kSparse);
  auto ints = v.options().dtype(at::kLong);
  auto n = v.size(0);
  auto v0 = v.index_select(0, f.select(1, 0)),
       v1 = v.index_select(0, f.select(1, 1)),
       v2 = v.index_select(0, f.select(1, 2));
  auto e0 = v2 - v1, e1 = v0 - v2, e2 = v1 - v0;
  auto cot = [](const at::Tensor &a, const at::Tensor &b) {
    return (a * b).sum(-1) /
           (at::norm(at::cross(a, b, -1), 2, {-1}, false) + 1e-8);
  };
  auto c0 = cot(e1, e2), c1 = cot(e2, e0), c2 = cot(e0, e1);
  auto ii = at::cat({f.select(1, 1), f.select(1, 2), f.select(1, 2),
                     f.select(1, 0), f.select(1, 0), f.select(1, 1)});
  auto jj = at::cat({f.select(1, 2), f.select(1, 1), f.select(1, 0),
                     f.select(1, 2), f.select(1, 1), f.select(1, 0)});
  auto w =
      at::sparse_coo_tensor(at::stack({ii, jj}),
                            at::cat({c0, c0, c1, c1, c2, c2}), {n, n}, options)
          .coalesce();
  w = ((w + w.t()) / 2).coalesce();
  auto sums = at::_sparse_sum(w, {1}).to_dense();
  auto diag = at::arange(n, ints);
  auto li = at::cat({at::stack({diag, diag}), w.indices()}, 1);
  auto lv = at::cat({sums, -w.values()});
  auto l =
      at::sparse_coo_tensor(li, lv, {n, n}, options).coalesce().to_sparse_csr();
  unknown_ = at::nonzero(at::logical_not(anchors)).select(1, 0);
  constrained_ = at::nonzero(anchors).select(1, 0);
  auto coo = l.to_sparse();
  li = coo.indices();
  lv = coo.values();
  auto mask = at::isin(li[0], unknown_);
  auto ui = li.index({Slice(), mask});
  auto uv = lv.index({mask});
  auto row = at::zeros({n}, ints);
  row.index_put_({unknown_}, at::arange(unknown_.size(0), ints));
  ui[0].copy_(row.index({ui[0]}));
  auto lu = at::sparse_coo_tensor(ui, uv, {unknown_.size(0), n}, options)
                .coalesce()
                .to_sparse_csr();
  btilde_ = at::_sparse_mm(lu, v);
  auto ffmask = at::isin(ui[1], unknown_),
       fgmask = at::isin(ui[1], constrained_);
  auto ffi = ui.index({Slice(), ffmask}).clone();
  auto ffv = uv.index({ffmask});
  auto cols = at::zeros({n}, ints);
  cols.index_put_({unknown_}, at::arange(unknown_.size(0), ints));
  ffi[1].copy_(cols.index({ffi[1]}));
  ff_ = at::sparse_coo_tensor(ffi, ffv, {unknown_.size(0), unknown_.size(0)},
                              options)
            .coalesce()
            .to_sparse_csr();
  auto fgi = ui.index({Slice(), fgmask}).clone();
  auto fgv = uv.index({fgmask});
  cols = at::zeros({n}, ints);
  cols.index_put_({constrained_}, at::arange(constrained_.size(0), ints));
  fgi[1].copy_(cols.index({fgi[1]}));
  fg_ = at::sparse_coo_tensor(fgi, fgv,
                              {unknown_.size(0), constrained_.size(0)}, options)
            .coalesce()
            .to_sparse_csr();
  auto ffcoo = ff_.to_sparse().coalesce();
  auto positive = at::sparse_coo_tensor(ffcoo.indices(), -ffcoo.values(),
                                        ffcoo.sizes(), options)
                      .coalesce()
                      .to_sparse_csr();
  factor_ = at::linalg_cholesky(positive.to_dense());
}
at::Tensor SomaLaplacian::forward(at::Tensor x) const {
  bool single = x.dim() == 2;
  if (single)
    x = x.unsqueeze(0);
  auto b = x.size(0);
  auto out = x.clone();
  auto g = x.index_select(1, constrained_)
               .permute({1, 0, 2})
               .reshape({constrained_.size(0), b * 3});
  auto rhs = btilde_.repeat({1, b}) - at::_sparse_mm(fg_, g);
  auto y = at::cholesky_solve(-rhs, factor_)
               .reshape({unknown_.size(0), b, 3})
               .permute({1, 0, 2});
  out.index_put_({Slice(), unknown_, Slice()}, y);
  return single ? out[0] : out;
}
} // namespace umr
