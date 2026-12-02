#pragma once
#include <filesystem>
#include <string>
#include <vector>
namespace umr {
int run_hiphi_batch(const std::vector<std::string> &,
                    const std::filesystem::path &);
}
