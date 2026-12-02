#include "umr/random.hpp"
#include "umr/array.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  umr::Pcg64 generator(std::stoull(argv[1]));
  umr::Cache output;
  int index = 0;
  for (auto [n, k] : std::vector<std::pair<int, int>>{{1, 0},
                                                      {1, 1},
                                                      {2, 1},
                                                      {20, 8},
                                                      {100, 32},
                                                      {4096, 456},
                                                      {10001, 400},
                                                      {10001, 1},
                                                      {17, 17}}) {
    auto data = generator.choice(n, k);
    std::vector<std::byte> bytes(data.size() * 8);
    std::memcpy(bytes.data(), data.data(), bytes.size());
    output.emplace_back(
        std::to_string(index++),
        umr::make_array("<i8", {data.size()}, false, std::move(bytes)));
  }
  umr::save_cache(argv[2], output);
}
