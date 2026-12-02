#pragma once
#include "umr/soma_reader.hpp"
namespace umr {
SomaRaw soma_mhr_template(const SomaRaw &sequence,
                          const std::filesystem::path &root = {});
Cache soma_mhr_motion(const SomaRaw &sequence,
                      const std::vector<int32_t> &frames, int batch_size = 16,
                      bool zero_fingers = false);
} // namespace umr
