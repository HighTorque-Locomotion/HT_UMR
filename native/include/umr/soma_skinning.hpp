#pragma once
#include <ATen/ATen.h>
#include <ATen/TensorIndexing.h>
#include <vector>
namespace umr {
class SomaSkinning {
public:
  SomaSkinning(std::vector<int64_t> parents, at::Tensor weights,
               at::Tensor bind, at::Tensor shape, at::Tensor orient = {},
               int64_t root = 1);
  void rebind(at::Tensor bind, at::Tensor shape);
  at::Tensor fk(at::Tensor rotations, at::Tensor translation = {},
                at::Tensor align = {}, bool absolute = false,
                at::Tensor local_translation = {}) const;
  at::Tensor skin(at::Tensor world) const;
  at::Tensor local_rotations() const {
    return local_.index({at::indexing::Ellipsis, at::indexing::Slice(0, 3),
                         at::indexing::Slice(0, 3)});
  }
  at::Tensor local_translations() const {
    return local_.index({at::indexing::Ellipsis, at::indexing::Slice(0, 3), 3});
  }
  at::Tensor weights() const { return weights_; }
  at::Tensor inverse() const { return inverse_; }

private:
  std::vector<int64_t> parents_;
  at::Tensor weights_, bind_, shape_, local_, inverse_, orient_, parent_orient_;
  int64_t root_;
};
at::Tensor soma_se3(at::Tensor rotation, at::Tensor translation);
at::Tensor soma_se3_inverse(at::Tensor world);
} // namespace umr
