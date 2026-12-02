#pragma once
#include "umr/kinematics.hpp"
#include <memory>
namespace umr {
class KDTree {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  explicit KDTree(const std::vector<Vec3> &vertices);
  ~KDTree();
  std::vector<intptr_t> query(const std::vector<Vec3> &points, size_t k) const;
};
} // namespace umr
