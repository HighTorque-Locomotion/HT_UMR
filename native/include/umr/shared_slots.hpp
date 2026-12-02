#pragma once
#include "umr/slots.hpp"
#include <optional>
namespace umr {
std::optional<std::vector<Float3>> transfer_shared_slots(
    const Value &config, const std::filesystem::path &root,
    const std::filesystem::path &slots_path, const std::string &field,
    const SlotData &slots, const std::vector<Float3> &vertices,
    const std::vector<Face> &faces, const std::string &model_type,
    const std::filesystem::path &model_dir, int nearest_k);
}
