#pragma once
#include "umr/pickle.hpp"
#include <array>
namespace umr {
std::array<double, 3> grail_object_scale(const Pickle &);
size_t write_grail_object_motion(const std::filesystem::path &, const Pickle &);
} // namespace umr
