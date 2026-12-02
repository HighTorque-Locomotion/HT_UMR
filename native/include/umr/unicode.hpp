#pragma once
#include "umr/array.hpp"
namespace umr {
Array unicode_strings(const std::vector<std::string> &);
Array unicode_scalar(const std::string &);
std::string unicode_scalar_text(const Array &);
} // namespace umr
