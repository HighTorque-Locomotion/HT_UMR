#pragma once
#include "umr/array.hpp"
#include <ATen/ATen.h>
namespace umr {
at::Tensor soma_usd_matrix(const Array &array);
at::Tensor soma_levelorder(at::Tensor local,
                           const std::vector<int64_t> &parents);
Cache read_soma_template_rig(const std::filesystem::path &,
                             const std::string &mesh);
Cache soma_public_rig(const Cache &, const std::vector<std::string> &names);
at::Tensor soma_world_to_local(at::Tensor, const std::vector<int64_t> &);
at::Tensor soma_local_to_world(at::Tensor, const std::vector<int64_t> &);
} // namespace umr
