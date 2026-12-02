#pragma once
#include "umr/soma_kinematics.hpp"
namespace umr {
std::filesystem::path resolve_soma_assets(const std::filesystem::path &root);
SomaRaw load_soma_bind_template(const std::filesystem::path &,
                                std::string lod = "mid");
Cache soma_motion(const SomaRaw &sequence, const SomaRaw &body,
                  const std::vector<int32_t> &frames, int batch_size = 16,
                  bool zero_fingers = false);
} // namespace umr
