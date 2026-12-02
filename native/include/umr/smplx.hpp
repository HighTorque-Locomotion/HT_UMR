#pragma once
#include "umr/array.hpp"
#include <ATen/ATen.h>
namespace umr {
at::Tensor array_tensor(const Array &);
Array tensor_array(const at::Tensor &);
struct BodyOutput {
  at::Tensor vertices, joints, shaped;
};
class SmplxModel {
  at::Tensor template_, shapedirs_, expr_dirs_, posedirs_, regressor_, parents_,
      weights_, faces_, landmark_faces_, landmark_bary_, extra_joints_;
  std::vector<int64_t> parent_ids_;
  at::Device device_;
  std::string model_type_;

public:
  explicit SmplxModel(const std::filesystem::path &npz,
                      at::Device device = at::kCPU,
                      std::string gender = "neutral",
                      std::string model_type = "smplx",
                      int64_t requested_betas = -1);
  BodyOutput forward(at::Tensor betas, at::Tensor pose,
                     at::Tensor translation) const;
  int64_t num_betas() const { return shapedirs_.size(2); }
  const at::Tensor &faces() const { return faces_; }
};
} // namespace umr
