#pragma once
#include "umr/array.hpp"
#include "umr/value.hpp"
namespace umr {
struct SomaRaw {
  Cache arrays;
  Value metadata;
};
SomaRaw read_soma_usd(const std::filesystem::path &);
SomaRaw read_soma_bvh(const std::filesystem::path &,
                      const std::filesystem::path &,
                      const std::filesystem::path &root = {});
} // namespace umr
