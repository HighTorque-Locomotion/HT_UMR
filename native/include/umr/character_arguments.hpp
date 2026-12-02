#pragma once
#include "umr/arguments.hpp"
namespace umr {
Value parse_character_arguments(const std::vector<std::string> &,
                                const std::filesystem::path &);
}
