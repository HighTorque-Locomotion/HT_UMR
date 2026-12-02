#pragma once
#include "umr/pickle.hpp"
namespace umr {
std::vector<int> transfer_vertex_labels(const Pickle &,
                                        const std::vector<int> &, size_t);
std::vector<int> load_smpl_transfer_labels(const std::filesystem::path &,
                                           const std::vector<int> &);
} // namespace umr
