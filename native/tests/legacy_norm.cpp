#include "umr/numerics.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto input = umr::load_cache(argv[1]);
  auto &a = input.at(0).second;
  if (a.dtype != "<f8" || a.shape.size() != 2 || a.shape[1] != 3)
    return 3;
  std::vector<double> norms(a.shape[0]);
  for (size_t i = 0; i < norms.size(); ++i)
    norms[i] = umr::legacy_target_norm3(
        reinterpret_cast<const double *>(a.data) + 3 * i);
  std::vector<std::byte> bytes(norms.size() * 8);
  std::memcpy(bytes.data(), norms.data(), bytes.size());
  umr::save_cache(argv[2],
                  {{"norms", umr::make_array("<f8", {norms.size()}, false,
                                             std::move(bytes))}});
}
