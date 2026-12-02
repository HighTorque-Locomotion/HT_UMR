#pragma once
#include "umr/soma_rig.hpp"
#include "umr/value.hpp"
#include <map>
namespace umr {
class SomaProcedural {
public:
  SomaProcedural(const Value &definition, const Cache &target_rig);
  const std::map<std::string, at::Tensor> &buffers() const { return buffers_; }
  at::Tensor orient(at::Tensor rotations) const;
  at::Tensor translations(at::Tensor world) const;
  at::Tensor twist_angles(at::Tensor rotations, at::Tensor world = {}) const;
  at::Tensor twist_rotations(at::Tensor rotations, at::Tensor world = {}) const;
  at::Tensor expand(at::Tensor rotations, at::Tensor world,
                    at::Tensor target_rotations,
                    at::Tensor target_translations) const;

private:
  std::map<std::string, at::Tensor> buffers_;
  std::vector<std::string> modes_;
  std::vector<int64_t> source_parents_, target_parents_;
  int64_t source_count_ = 0, target_count_ = 0, single_axis_ = -1;
  at::Tensor get(const std::string &name, const at::Tensor &like) const;
};
} // namespace umr
