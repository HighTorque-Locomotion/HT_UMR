#pragma once
#include <filesystem>
#include <string>
#include <vector>
namespace umr {
void run_hiphi_asset_cli(const std::vector<std::string> &,
                         const std::filesystem::path &);
}
