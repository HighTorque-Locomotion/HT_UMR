#pragma once
#include "umr/config.hpp"
namespace umr {
std::filesystem::path export_adapt_viewer(const Value &,
                                          const std::filesystem::path &,
                                          const std::filesystem::path &,
                                          const std::filesystem::path &);
}
