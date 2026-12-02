// MT19937 / legacy polar Gaussian and masked interval operations follow
// NumPy's randomkit/legacy-distributions. NumPy license in reference/.
#include "umr/legacy_random.hpp"
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace umr {
void LegacyRandom::initialize(uint32_t seed) {
  state_[0] = seed;
  for (uint32_t i = 1; i < 624; ++i)
    state_[i] = 1812433253U * (state_[i - 1] ^ (state_[i - 1] >> 30)) + i;
  position_ = 624;
}
LegacyRandom::LegacyRandom(uint64_t seed, bool python_seed) {
  if (!python_seed) {
    if (seed > UINT32_MAX)
      throw std::invalid_argument("Seed must be between 0 and 2**32 - 1");
    initialize(seed);
    return;
  }
  std::vector<uint32_t> key{uint32_t(seed)};
  if (seed >> 32)
    key.push_back(seed >> 32);
  initialize(19650218U);
  size_t i = 1, j = 0;
  for (size_t k = std::max(size_t(624), key.size()); k; --k) {
    state_[i] =
        (state_[i] ^ ((state_[i - 1] ^ (state_[i - 1] >> 30)) * 1664525U)) +
        key[j] + j;
    ++i;
    ++j;
    if (i >= 624) {
      state_[0] = state_[623];
      i = 1;
    }
    if (j >= key.size())
      j = 0;
  }
  for (size_t k = 623; k; --k) {
    state_[i] =
        (state_[i] ^ ((state_[i - 1] ^ (state_[i - 1] >> 30)) * 1566083941U)) -
        i;
    ++i;
    if (i >= 624) {
      state_[0] = state_[623];
      i = 1;
    }
  }
  state_[0] = 0x80000000U;
}
uint32_t LegacyRandom::next32() {
  if (position_ >= 624) {
    for (size_t i = 0; i < 624; ++i) {
      uint32_t y =
          (state_[i] & 0x80000000U) | (state_[(i + 1) % 624] & 0x7fffffffU);
      state_[i] =
          state_[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfU : 0U);
    }
    position_ = 0;
  }
  uint32_t y = state_[position_++];
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680U;
  y ^= (y << 15) & 0xefc60000U;
  y ^= y >> 18;
  return y;
}
double LegacyRandom::uniform() {
  uint32_t a = next32() >> 5, b = next32() >> 6;
  return (a * 67108864. + b) / 9007199254740992.;
}
double LegacyRandom::normal() {
  if (has_gaussian_) {
    has_gaussian_ = false;
    return gaussian_;
  }
  double x1, x2, r;
  do {
    x1 = 2. * uniform() - 1.;
    x2 = 2. * uniform() - 1.;
    r = x1 * x1 + x2 * x2;
  } while (r >= 1. || r == 0.);
  double f = std::sqrt(-2. * std::log(r) / r);
  gaussian_ = f * x1;
  has_gaussian_ = true;
  return f * x2;
}
uint32_t LegacyRandom::interval(uint32_t maximum) {
  if (maximum == 0)
    return 0;
  uint32_t mask = maximum;
  mask |= mask >> 1;
  mask |= mask >> 2;
  mask |= mask >> 4;
  mask |= mask >> 8;
  mask |= mask >> 16;
  uint32_t value;
  do {
    value = next32() & mask;
  } while (value > maximum);
  return value;
}
std::vector<int64_t> LegacyRandom::permutation(size_t count) {
  if (count > UINT32_MAX)
    throw std::invalid_argument("Legacy permutation exceeds 32-bit population");
  std::vector<int64_t> out(count);
  std::iota(out.begin(), out.end(), 0);
  for (size_t i = count; i > 1; --i)
    std::swap(out[i - 1], out[interval(i - 1)]);
  return out;
}
} // namespace umr
