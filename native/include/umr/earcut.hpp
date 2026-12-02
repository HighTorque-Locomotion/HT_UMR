#pragma once
#include <array>
#include <vector>
namespace umr {
std::vector<std::array<int, 3>>
earcut_polygon(const std::vector<std::array<double, 2>> &);
}
