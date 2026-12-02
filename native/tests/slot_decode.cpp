#include "umr/slots.hpp"
#include "umr/unicode.hpp"
#include <cstring>
#include <iostream>
int main(int argc, char **argv) try {
  if (argc != 4)
    return 2;
  auto result = umr::load_slots(argv[1], argv[2], "points");
  std::vector<std::byte> bytes(result.points.size() * sizeof(umr::Float3));
  std::memcpy(bytes.data(), result.points.data(), bytes.size());
  umr::save_cache(argv[3],
                  {{"points", umr::make_array("<f4", {result.points.size(), 3},
                                              false, std::move(bytes))},
                   {"name", umr::unicode_scalar(result.name)},
                   {"center", umr::unicode_scalar(result.center_mode)}});
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
