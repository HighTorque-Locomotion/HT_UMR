#pragma once
#include "umr/coacd.hpp"
#include "umr/config.hpp"
namespace umr {
Value convert_grail_sequence(const std::filesystem::path &recon,
                             const std::filesystem::path &data_root,
                             const std::filesystem::path &output,
                             const CoacdOptions &, bool overwrite = false,
                             bool validate = true);
std::filesystem::path prepare_grail_assets(const std::string &,
                                           const std::filesystem::path &,
                                           const Value &, bool force, bool dry,
                                           const std::filesystem::path &work,
                                           const std::filesystem::path &repo);
} // namespace umr
