#pragma once
#include <cstdint>
#include <vector>
namespace umr {
// NumPy 1.26.4 SeedSequence + PCG64, including its buffered uint32 stream.
class Pcg64 {
  __uint128_t state_ = 0, increment_ = 0;
  bool has32_ = false;
  uint32_t buffered_ = 0;
  void step();

public:
  explicit Pcg64(uint64_t seed);
  explicit Pcg64(const std::vector<uint32_t> &entropy);
  uint64_t next64();
  uint32_t next32();
  uint64_t bounded(uint64_t inclusive);
  std::vector<int64_t> choice(int64_t population, int64_t count);
};
} // namespace umr
