#include "umr/array.hpp"
#include "umr/numerics.hpp"
#include <cstring>
#include <string_view>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  auto cache = umr::load_cache(argv[1]);
  auto a = cache[0].second, b = cache[1].second;
  auto av = umr::matrix_view(a), bv = umr::matrix_view(b);
  if (std::string_view(argv[3]) == "gram") {
    bv = av;
    av = av.transpose();
  }
  auto result = umr::matmul(av, bv);
  std::vector<std::byte> bytes(result.size() * sizeof(double));
  std::memcpy(bytes.data(), result.data(), bytes.size());
  umr::save_cache(argv[2],
                  {{"result", umr::make_array("<f8", {av.rows, bv.cols}, false,
                                              std::move(bytes))}});
  return 0;
}
