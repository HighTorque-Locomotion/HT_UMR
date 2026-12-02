#pragma once
#include "umr/training.hpp"
#include "umr/value.hpp"
#include <filesystem>
namespace umr {
void save_training_checkpoint(const std::filesystem::path &,
                              CorrespondenceModel &,
                              const CorrespondenceAdamW &, const Value &args,
                              const std::vector<std::string> &names,
                              at::Tensor sort_index, at::Tensor edge_index,
                              int64_t epoch, double learning_rate);
} // namespace umr
