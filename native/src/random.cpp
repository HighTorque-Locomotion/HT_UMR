// Adapted from NumPy v1.26.4 bit_generator.pyx, _generator.pyx,
// distributions.c and PCG64. Licenses: reference/NUMPY-LICENSE.txt and
// reference/PCG64-LICENSE.txt. No Python or NumPy runtime dependency.
#include "umr/random.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <set>
#include <stdexcept>
namespace umr {
namespace {
uint32_t hashmix(uint32_t value, uint32_t &constant) {
  value ^= constant;
  constant *= 0x931e8875U;
  value *= constant;
  return value ^ (value >> 16);
}
uint32_t mix(uint32_t x, uint32_t y) {
  uint32_t result = 0xca01f9ddU * x - 0x4973f715U * y;
  return result ^ (result >> 16);
}
std::vector<uint32_t> entropy(uint64_t seed) {
  std::vector<uint32_t> out{uint32_t(seed)};
  if (seed >> 32)
    out.push_back(seed >> 32);
  return out;
}
} // namespace
Pcg64::Pcg64(uint64_t seed) : Pcg64(entropy(seed)) {}
Pcg64::Pcg64(const std::vector<uint32_t> &seed) {
  std::array<uint32_t, 4> pool;
  uint32_t constant = 0x43b0d7e5U;
  for (size_t i = 0; i < 4; ++i)
    pool[i] = hashmix(i < seed.size() ? seed[i] : 0, constant);
  for (size_t src = 0; src < 4; ++src)
    for (size_t dst = 0; dst < 4; ++dst)
      if (src != dst)
        pool[dst] = mix(pool[dst], hashmix(pool[src], constant));
  for (size_t src = 4; src < seed.size(); ++src)
    for (auto &dst : pool)
      dst = mix(dst, hashmix(seed[src], constant));
  constant = 0x8b51f9ddU;
  std::array<uint32_t, 8> words;
  for (size_t i = 0; i < 8; ++i) {
    uint32_t v = pool[i % 4] ^ constant;
    constant *= 0x58f38dedU;
    v *= constant;
    words[i] = v ^ (v >> 16);
  }
  std::array<uint64_t, 4> wide;
  for (size_t i = 0; i < 4; ++i)
    wide[i] = uint64_t(words[i * 2]) | (uint64_t(words[i * 2 + 1]) << 32);
  auto initial = (__uint128_t(wide[0]) << 64) | wide[1];
  increment_ = (((__uint128_t(wide[2]) << 64) | wide[3]) << 1) | 1;
  step();
  state_ += initial;
  step();
}
void Pcg64::step() {
  state_ = state_ * ((__uint128_t(2549297995355413924ULL) << 64) |
                     4865540595714422341ULL) +
           increment_;
}
uint64_t Pcg64::next64() {
  step();
  return std::rotr(uint64_t(state_ >> 64) ^ uint64_t(state_),
                   int(state_ >> 122));
}
uint32_t Pcg64::next32() {
  if (has32_) {
    has32_ = false;
    return buffered_;
  }
  auto v = next64();
  has32_ = true;
  buffered_ = v >> 32;
  return uint32_t(v);
}
uint64_t Pcg64::bounded(uint64_t inclusive) {
  if (!inclusive)
    return 0;
  if (inclusive <= UINT32_MAX) {
    if (inclusive == UINT32_MAX)
      return next32();
    uint32_t range = uint32_t(inclusive) + 1;
    uint64_t product = uint64_t(next32()) * range;
    uint32_t leftover = uint32_t(product);
    if (leftover < range) {
      uint32_t threshold = (UINT32_MAX - uint32_t(inclusive)) % range;
      while (leftover < threshold) {
        product = uint64_t(next32()) * range;
        leftover = uint32_t(product);
      }
    }
    return product >> 32;
  }
  if (inclusive == UINT64_MAX)
    return next64();
  uint64_t range = inclusive + 1;
  __uint128_t product = __uint128_t(next64()) * range;
  uint64_t leftover = uint64_t(product);
  if (leftover < range) {
    uint64_t threshold = (UINT64_MAX - inclusive) % range;
    while (leftover < threshold) {
      product = __uint128_t(next64()) * range;
      leftover = uint64_t(product);
    }
  }
  return product >> 64;
}
std::vector<int64_t> Pcg64::choice(int64_t population, int64_t count) {
  if (population < 0 || count < 0 || count > population)
    throw std::invalid_argument("invalid choice population or sample size");
  std::vector<int64_t> out;
  auto shuffle = [&](int64_t first) {
    for (int64_t i = out.size() - 1; i >= first; --i) {
      int64_t j = bounded(i);
      std::swap(out[i], out[j]);
    }
  };
  if (population > 10000 && count > population / 50) {
    out.resize(population);
    std::iota(out.begin(), out.end(), 0);
    shuffle(std::max<int64_t>(population - count, 1));
    return {out.end() - count, out.end()};
  }
  std::set<int64_t> used;
  for (int64_t j = population - count; j < population; ++j) {
    int64_t v = bounded(j);
    if (used.contains(v))
      v = j;
    used.insert(v);
    out.push_back(v);
  }
  shuffle(1);
  return out;
}
} // namespace umr
