#pragma once
#include <array>
#include <filesystem>
namespace umr {
void export_grail_usd_obj(const std::filesystem::path &usd,
                          const std::filesystem::path &obj,
                          const std::filesystem::path &texture,
                          const std::array<double, 3> &scale);
}
