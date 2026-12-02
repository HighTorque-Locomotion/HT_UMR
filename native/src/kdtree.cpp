#include "umr/kdtree.hpp"
#include "ckdtree_decl.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
namespace umr {
struct KDTree::Impl {
  ckdtree tree{};
  std::vector<Vec3> data;
  std::vector<intptr_t> indices;
  std::vector<ckdtreenode> nodes;
  double mins[3]{}, maxes[3]{};
  explicit Impl(const std::vector<Vec3> &vertices)
      : data(vertices), indices(vertices.size()) {
    std::iota(indices.begin(), indices.end(), 0);
    for (int k = 0; k < 3; ++k) {
      if (!data.empty())
        mins[k] = maxes[k] = data[0][k];
      for (auto &p : data) {
        if (!std::isfinite(p[k]))
          throw std::invalid_argument(
              "data must be finite, check for nan or inf values");
        mins[k] = std::min(mins[k], p[k]);
        maxes[k] = std::max(maxes[k], p[k]);
      }
    }
    tree.tree_buffer = &nodes;
    tree.raw_data = reinterpret_cast<double *>(data.data());
    tree.n = data.size();
    tree.m = 3;
    tree.leafsize = 16;
    tree.raw_maxes = maxes;
    tree.raw_mins = mins;
    tree.raw_indices = indices.data();
    tree.raw_boxsize_data = nullptr;
    double tmpmin[3], tmpmax[3];
    std::copy(mins, mins + 3, tmpmin);
    std::copy(maxes, maxes + 3, tmpmax);
    build_ckdtree(&tree, 0, tree.n, tmpmax, tmpmin, 1, 1);
    tree.ctree = nodes.data();
    tree.size = nodes.size();
    for (auto &node : nodes)
      if (node.split_dim == -1) {
        node.less = nullptr;
        node.greater = nullptr;
      } else {
        node.less = nodes.data() + node._less;
        node.greater = nodes.data() + node._greater;
      }
  }
};
KDTree::KDTree(const std::vector<Vec3> &vertices)
    : impl_(std::make_unique<Impl>(vertices)) {}
KDTree::~KDTree() = default;
std::vector<intptr_t> KDTree::query(const std::vector<Vec3> &points,
                                    size_t k) const {
  if (k == 0)
    throw std::invalid_argument(
        "zero-size array to reduction operation maximum which has no identity");
  for (auto &p : points)
    for (double x : p)
      if (!std::isfinite(x))
        throw std::invalid_argument("query points must be finite");
  std::vector<intptr_t> ks(k), indices(points.size() * k);
  std::iota(ks.begin(), ks.end(), 1);
  std::vector<double> distances(indices.size());
  query_knn(&impl_->tree, distances.data(), indices.data(),
            reinterpret_cast<const double *>(points.data()), points.size(),
            ks.data(), k, k, 0., 2., std::numeric_limits<double>::infinity());
  return indices;
}
} // namespace umr
