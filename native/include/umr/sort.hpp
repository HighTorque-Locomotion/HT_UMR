#pragma once
#include <cstddef>
#include <vector>
namespace umr {
std::vector<size_t> argsort(const std::vector<double> &input);
std::vector<size_t> argpartition(const std::vector<double> &input, size_t kth);
} // namespace umr
