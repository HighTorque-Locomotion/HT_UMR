#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace umr {
// MT19937 legacy NumPy stream and CPython integer-seed initialization.
class LegacyRandom {
  std::array<uint32_t, 624> state_;
  size_t position_ = 624;
  bool has_gaussian_ = false;
  double gaussian_ = 0;
  void initialize(uint32_t);

public:
  explicit LegacyRandom(uint64_t seed, bool python_seed = false);
  uint32_t next32();
  double uniform();
  double normal();
  uint32_t interval(uint32_t maximum);
  std::vector<int64_t> permutation(size_t count);
};
} // namespace umr
