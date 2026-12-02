#pragma once
#include <filesystem>
#include <string>
#include <vector>
namespace umr {
int run_grail_asset_cli(const std::vector<std::string> &,
                        const std::filesystem::path &);
void run_grail_asset_worker();
} // namespace umr
