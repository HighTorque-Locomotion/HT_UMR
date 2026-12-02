#include "umr/array.hpp"
#include <cstring>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::vector<std::byte> bytes(6 * sizeof(double));
  double data[] = {0., -0., 1.5, 2., 3., 4.};
  std::memcpy(bytes.data(), data, sizeof(data));
  auto a = umr::make_array("<f8", {2, 3}, false, std::move(bytes));
  auto reverse = a;
  reverse.data += 2 * sizeof(double);
  reverse.strides[1] = -static_cast<ptrdiff_t>(sizeof(double));
  auto broadcast = a;
  broadcast.strides[0] = 0;
  auto transpose = a;
  transpose.shape = {3, 2};
  transpose.strides = {sizeof(double), 3 * sizeof(double)};
  // Deliberately keep a noncontiguous C-order view, as np.save serializes it.
  umr::save_cache(argv[1], {{"generated", a}, {"reverse", reverse},
                          {"broadcast", broadcast}, {"transpose", transpose}}, true);
  return 0;
}
